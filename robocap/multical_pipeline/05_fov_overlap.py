#!/usr/bin/env python
"""Field of view and angular overlap between the front and eye cameras.

Fisheye model (OpenCV / Kannala-Brandt), for a ray at angle theta from the optical axis:
  theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
  (u, v)  = (fx * theta_d * cos(phi) + cx,  fy * theta_d * sin(phi) + cy)
Angles are obtained by inverting theta_d(theta) with a checked Newton solve (not
cv2.fisheye.undistortPoints, which does not reliably converge at wide angles).

The front -> eye rotation is taken from the calibration AND re-estimated independently
from the raw board detections (PnP per camera per frame), as a check of the pose convention.

Overlap is measured in the plane containing both optical axes, for rays at infinity
and at finite depths (parallax from the baseline).

Usage:
  python 05_fov_overlap.py [--calib work/calib_fisheye_rolling]
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWS = ["left", "left_front", "left_eye", "right", "right_front", "right_eye"]


class Fisheye:
  def __init__(self, K, dist, image_size):
    self.K, self.k = np.array(K, dtype=np.float64), np.array(dist, dtype=np.float64).ravel()
    self.w, self.h = image_size
    self.theta_max = self._monotonic_limit()

  def theta_d(self, t):
    k1, k2, k3, k4 = self.k
    t2 = t * t
    return t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

  def dtheta_d(self, t):
    k1, k2, k3, k4 = self.k
    t2 = t * t
    return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

  def _monotonic_limit(self):
    t = np.linspace(0, np.pi, 100001)
    bad = np.nonzero(self.dtheta_d(t) <= 0)[0]
    return t[bad[0]] if len(bad) else np.pi

  def theta(self, td):
    """ Invert theta_d(theta) with Newton, checking convergence """
    t = np.array(td, dtype=np.float64)
    for _ in range(50):
      t = t - (self.theta_d(t) - td) / self.dtheta_d(t)
    assert np.all(np.abs(self.theta_d(t) - td) < 1e-10), "theta inversion did not converge"
    assert np.all((t >= 0) & (t < self.theta_max)), "theta outside monotonic range of the model"
    return t

  def unproject(self, uv):
    """ pixels [N,2] -> unit rays [N,3] """
    fx, fy, cx, cy, s = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], self.K[0, 1]
    y = (uv[:, 1] - cy) / fy
    x = (uv[:, 0] - cx - s * y) / fx
    td = np.hypot(x, y)
    t = self.theta(td)
    scale = np.where(td > 1e-12, np.sin(t) / np.maximum(td, 1e-12), 1.0)
    return np.stack([x * scale, y * scale, np.cos(t)], 1)

  def project(self, rays):
    """ rays [N,3] -> pixels [N,2], valid [N] (inside image and model range) """
    n = np.linalg.norm(rays, axis=1)
    t = np.arccos(np.clip(rays[:, 2] / n, -1, 1))
    rxy = np.hypot(rays[:, 0], rays[:, 1])
    td = self.theta_d(t)
    scale = np.where(rxy > 1e-12, td / np.maximum(rxy, 1e-12), 0.0)
    x, y = rays[:, 0] * scale, rays[:, 1] * scale
    u = self.K[0, 0] * x + self.K[0, 1] * y + self.K[0, 2]
    v = self.K[1, 1] * y + self.K[1, 2]
    valid = (t < self.theta_max) & (u >= 0) & (u <= self.w) & (v >= 0) & (v <= self.h)
    return np.stack([u, v], 1), valid

  def edge_angles(self):
    cx, cy = self.K[0, 2], self.K[1, 2]
    pts = dict(left=(0, cy), right=(self.w, cy), top=(cx, 0), bottom=(cx, self.h),
               top_left=(0, 0), bottom_right=(self.w, self.h))
    rays = self.unproject(np.array(list(pts.values()), dtype=np.float64))
    return {k: np.degrees(np.arccos(r[2])) for k, r in zip(pts, rays)}


def load_calibration(calib_dir):
  with open(os.path.join(calib_dir, "calibration.json")) as f:
    d = json.load(f)
  cameras = {k: Fisheye(c["K"], c["dist"], c["image_size"]) for k, c in d["cameras"].items()}
  poses = {}  # 4x4 maps master-camera coordinates -> camera coordinates
  for k, t in d["camera_poses"].items():
    M = np.eye(4); M[:3, :3] = t["R"]; M[:3, 3] = np.ravel(t["T"])
    poses[k.split("_to_")[0]] = M
  return cameras, poses


def rotation_angle(R):
  return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def mean_rotation(Rs):
  U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
  R = U @ Vt
  return R * np.sign(np.linalg.det(R))


def relative_rotation_from_detections(detections, cameras, board_points, a, b, min_points=20):
  """ Independent estimate of R_{a->b} from per-frame board PnP in each camera """
  ia, ib = VIEWS.index(a), VIEWS.index(b)
  Rs = []
  for da, db in zip(detections[ia], detections[ib]):
    da, db = da[0], db[0]
    if len(da.ids) < min_points or len(db.ids) < min_points:
      continue
    R = []
    for cam, det in [(cameras[a], da), (cameras[b], db)]:
      rays = cam.unproject(np.asarray(det.corners, dtype=np.float64))
      ok = rays[:, 2] > 0.2  # keep to < ~78 deg for a well conditioned perspective PnP
      if ok.sum() < min_points:
        break
      norm = (rays[ok, :2] / rays[ok, 2:]).astype(np.float64)
      found, rvec, tvec = cv2.solvePnP(board_points[det.ids[ok]].astype(np.float64), norm,
                                      np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
      if not found:
        break
      R.append(cv2.Rodrigues(rvec)[0])
    if len(R) == 2:
      Rs.append(R[1] @ R[0].T)
  Rs = np.array(Rs)
  R0 = mean_rotation(Rs)
  err = np.array([rotation_angle(R @ R0.T) for R in Rs])
  inliers = err < max(3 * np.median(err), 0.5)
  return mean_rotation(Rs[inliers]), len(Rs), inliers.sum(), np.median(err)


def plane_overlap(cam_a, cam_b, R_ab, t_ab, depth=None, step=0.01):
  """ Angular coverage of a and b in the plane containing both optical axes (a's frame).
  Returns intervals in degrees measured from a's optical axis towards b's axis. """
  za = np.array([0, 0, 1.0])
  zb = R_ab.T @ za  # b's optical axis in a's frame
  u = zb - (zb @ za) * za
  u /= np.linalg.norm(u)
  axis_angle = np.degrees(np.arctan2(zb @ u, zb @ za))

  phi = np.radians(np.arange(-180, 180, step))
  dirs = np.cos(phi)[:, None] * za + np.sin(phi)[:, None] * u
  pts = dirs if depth is None else dirs * depth
  _, va = cam_a.project(pts)
  pts_b = pts @ R_ab.T + (0 if depth is None else t_ab)
  _, vb = cam_b.project(pts_b)

  deg = np.degrees(phi)
  interval = lambda m: (deg[m].min(), deg[m].max()) if m.any() else None
  return axis_angle, interval(va), interval(vb), interval(va & vb), u


def boundary_in(cam_a, cam_b, T_ab, depth, n=400):
  """ Outline of camera b's image as seen in camera a, for points at `depth` metres from b """
  w, h = cam_b.w, cam_b.h
  edge = np.concatenate([
    np.stack([np.linspace(0, w, n), np.zeros(n)], 1), np.stack([np.full(n, w), np.linspace(0, h, n)], 1),
    np.stack([np.linspace(w, 0, n), np.full(n, h)], 1), np.stack([np.zeros(n), np.linspace(h, 0, n)], 1)])
  pts_b = cam_b.unproject(edge) * depth
  T_ba = np.linalg.inv(T_ab)
  uv, valid = cam_a.project(pts_b @ T_ba[:3, :3].T + T_ba[:3, 3])
  return uv, valid


def draw_overlap(detections, filenames, image_path, cameras, poses, a, b, out_dir, depth):
  """ Frame with most shared corners: draw b's field of view into a and vice versa """
  ia, ib = VIEWS.index(a), VIEWS.index(b)
  shared = [len(np.intersect1d(da[0].ids, db[0].ids)) for da, db in zip(detections[ia], detections[ib])]
  f = int(np.argmax(shared))
  T_ab = poses[b] @ np.linalg.inv(poses[a])

  os.makedirs(out_dir, exist_ok=True)
  for x, y, T in [(a, b, T_ab), (b, a, np.linalg.inv(T_ab))]:
    ix = VIEWS.index(x)
    image = cv2.imread(os.path.join(image_path, filenames[ix][f]))
    uv, valid = boundary_in(cameras[x], cameras[y], T, depth)
    for p, q, ok in zip(uv[:-1], uv[1:], valid[:-1] & valid[1:]):
      if ok:
        cv2.line(image, tuple(np.int32(p)), tuple(np.int32(q)), (0, 0, 255), 4, cv2.LINE_AA)
    for c in np.asarray(detections[ix][f][0].corners):
      cv2.circle(image, tuple(np.int32(c)), 4, (0, 255, 0), -1)
    cv2.putText(image, f"{x}: red = edge of {y} view at {depth:.1f} m", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3, cv2.LINE_AA)
    name = os.path.join(out_dir, f"{x}__edge_of_{y}.jpg")
    cv2.imwrite(name, image)
    print(f"wrote {name} (frame {filenames[ix][f]}, {shared[f]} shared corners)")


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--calib", default=os.path.join(HERE, "work", "calib_fisheye_rolling"))
  parser.add_argument("--board", default=os.path.join(HERE, "charuco_12x9.yaml"))
  parser.add_argument("--images", default=os.path.join(HERE, "work", "images"))
  parser.add_argument("--draw_depth", type=float, default=0.5, help="depth (m) of the drawn view edges")
  parser.add_argument("--draw", default=os.path.join(HERE, "work", "overlap_check"),
                      help="write overlay images here ('' to disable)")
  args = parser.parse_args()

  cameras, poses = load_calibration(args.calib)

  # sanity check own projection against OpenCV for moderate angles
  cam = cameras["left_front"]
  test = np.array([[0.3, -0.2, 1.0], [-0.8, 0.4, 1.0], [1.5, 0.5, 1.0]])
  ref = cv2.fisheye.projectPoints(test.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.k)[0].reshape(-1, 2)
  assert np.allclose(cam.project(test)[0], ref, atol=1e-6), "projection mismatch with cv2.fisheye"
  assert np.allclose(cam.project(cam.unproject(ref))[0], ref, atol=1e-6), "unproject is not the inverse"

  print("Field of view (angle of image edge from the optical axis, principal point row/column):")
  print(f"{'camera':12s} {'left':>6s} {'right':>6s} {'HFOV':>6s} | {'top':>6s} {'bottom':>6s} {'VFOV':>6s} | {'DFOV':>6s}")
  for n in VIEWS:
    e = cameras[n].edge_angles()
    print(f"{n:12s} {e['left']:6.1f} {e['right']:6.1f} {e['left'] + e['right']:6.1f} | "
          f"{e['top']:6.1f} {e['bottom']:6.1f} {e['top'] + e['bottom']:6.1f} | {e['top_left'] + e['bottom_right']:6.1f}")

  from multical.config.runtime import find_board_config
  board = list(find_board_config(HERE, board_file=args.board).values())[0]
  with open(os.path.join(args.calib, "calibration.detections.pkl"), "rb") as f:
    cache = pickle.load(f)
  detections, filenames = cache.detected_points, cache.cache_key["filenames"]

  pairs = [("left_front", "left_eye"), ("right_front", "right_eye"),
           ("left_front", "right_eye"), ("right_front", "left_eye")]
  for a, b in pairs:
    T_ab = poses[b] @ np.linalg.inv(poses[a])  # a -> b
    R_cal, t_ab = T_ab[:3, :3], T_ab[:3, 3]
    R_det, n, n_in, med = relative_rotation_from_detections(detections, cameras, board.points, a, b)

    print(f"\n=== {a} -> {b} ===")
    print(f"rotation between optical axes: calibration {rotation_angle(R_cal):.2f} deg, "
          f"independent PnP {rotation_angle(R_det):.2f} deg ({n_in}/{n} frames, median spread {med:.2f} deg), "
          f"difference {rotation_angle(R_cal @ R_det.T):.2f} deg")
    zb = R_cal.T @ np.array([0, 0, 1.0])
    print(f"{b} optical axis in {a} frame (x right, y down, z forward): {np.round(zb, 3)}  "
          f"-> pitch {np.degrees(np.arctan2(zb[1], zb[2])):+.2f} deg (down +), "
          f"yaw {np.degrees(np.arctan2(zb[0], zb[2])):+.2f} deg (right +)")
    print(f"baseline {np.linalg.norm(t_ab) * 1000:.1f} mm")

    for depth in [None, 1.0, 0.5, 0.3]:
      axis_angle, Ia, Ib, Io, _ = plane_overlap(cameras[a], cameras[b], R_cal, t_ab, depth)
      label = "infinity" if depth is None else f"{depth:.1f} m"
      if depth is None:
        print(f"in the plane of both optical axes, angle between axes {axis_angle:.2f} deg:")
      print(f"  {label:>8s}: {a} {Ia[0]:+.2f}..{Ia[1]:+.2f}, {b} {Ib[0]:+.2f}..{Ib[1]:+.2f}  "
            f"-> overlap {Io[0]:+.2f}..{Io[1]:+.2f} = {Io[1] - Io[0]:.2f} deg, "
            f"combined {max(Ia[1], Ib[1]) - min(Ia[0], Ib[0]):.2f} deg")

    if args.draw and b.endswith("eye") and a.split("_")[0] == b.split("_")[0]:
      draw_overlap(detections, filenames, args.images, cameras, poses, a, b, args.draw, args.draw_depth)


if __name__ == "__main__":
  main()
