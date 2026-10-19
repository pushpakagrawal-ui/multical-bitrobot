#!/usr/bin/env python
"""Estimate the video -> IMU clock offset t0 (t_imu = video_pts + t0) and the gyro bias of any recording.

Each recording starts the IMU clock at a different point, so the offset estimated on the
calibration recording (06_gyro_align.py) does not carry over. This needs no board:
  1. camera rotation between consecutive frames of one camera, from KLT tracks unprojected with
     the fisheye calibration and a RANSAC rotation fit (head motion is rotation dominated)
  2. camera angular velocity  w_cam = -log(R_{k+1,k}) / dt
  3. gyro averaged over each frame interval, rotated into the camera: R_cam_imu * w_imu
  4. t0 maximising the correlation of the two 3D angular-velocity signals (coarse grid, then refined)
  5. gyro bias (IMU frame, rad/s) = robust mean of  w_imu - R_cam_imu^T w_cam  at that t0
     (raw-count gyro converted with the calibrated scale; slam-rs subtracts it as calib_gyro_bias)

Usage:
  python 09_estimate_time_offset.py --data <dir> --prefix robocap_segment2 [--vio work/vio_calib]
"""
import argparse
import json
import os
import sqlite3
import subprocess

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_ORDER = ["left_front", "right_front", "left_eye", "right_eye", "left", "right"]


def video_pts(video):
  out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout
  return np.sort(np.array([float(x) for x in out.split() if x.strip()]))


def rotation_ransac(r1, r2, iters=200, thresh_deg=0.3, rng=np.random.default_rng(0)):
  """ R with r2 ~ R r1 for unit rays, RANSAC over 3-point Kabsch fits """
  def kabsch(a, b):
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt
  best, best_in = None, None
  cos_t = np.cos(np.radians(thresh_deg))
  for _ in range(iters):
    idx = rng.choice(len(r1), 3, replace=False)
    R = kabsch(r1[idx], r2[idx])
    inl = np.sum((r1 @ R.T) * r2, 1) > cos_t
    if best_in is None or inl.sum() > best_in.sum():
      best, best_in = R, inl
  if best_in.sum() < 15:
    return None, 0
  return kabsch(r1[best_in], r2[best_in]), int(best_in.sum())


def visual_angular_velocity(video, K, D, scale, max_frames):
  cap = cv2.VideoCapture(video)
  Ks = K.copy(); Ks[:2] *= scale
  prev, prev_pts = None, None
  w, ok = [], []
  k = 0
  while True:
    grabbed, frame = cap.read()
    if not grabbed or (max_frames and k >= max_frames):
      break
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if prev is not None:
      R = None
      if prev_pts is not None and len(prev_pts) >= 20:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, prev_pts, None, winSize=(21, 21), maxLevel=3)
        good = st.ravel() == 1
        if good.sum() >= 20:
          p1, p2 = prev_pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
          x1 = cv2.fisheye.undistortPoints(p1.reshape(-1, 1, 2).astype(np.float64), Ks, D).reshape(-1, 2)
          x2 = cv2.fisheye.undistortPoints(p2.reshape(-1, 1, 2).astype(np.float64), Ks, D).reshape(-1, 2)
          r1 = np.c_[x1, np.ones(len(x1))]; r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
          r2 = np.c_[x2, np.ones(len(x2))]; r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
          keep = (r1[:, 2] > 0.35) & (r2[:, 2] > 0.35)  # within ~70 deg of the axis
          if keep.sum() >= 20:
            R, _ = rotation_ransac(r1[keep], r2[keep])
      w.append(Rotation.from_matrix(R).as_rotvec() if R is not None else np.zeros(3))
      ok.append(R is not None)
    prev = g
    prev_pts = cv2.goodFeaturesToTrack(g, maxCorners=400, qualityLevel=0.01, minDistance=12)
    k += 1
  return np.array(w), np.array(ok)


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--data", required=True)
  p.add_argument("--prefix", required=True)
  p.add_argument("--vio", default=os.path.join(HERE, "work", "vio_calib"))
  p.add_argument("--camera", default="left_front")
  p.add_argument("--scale", type=float, default=0.5)
  p.add_argument("--max_frames", type=int, default=0, help="only use the first N frames (0 = all)")
  p.add_argument("--search", type=float, default=10.0, help="search margin around the plausible range (s)")
  p.add_argument("--out", help="write the result as json here")
  a = p.parse_args()

  meta = json.load(open(os.path.join(a.vio, "vio_calib_meta.json")))
  c = yaml.safe_load(open(os.path.join(a.vio, "kalibr-camchain-imucam.yaml")))[f"cam{CALIB_ORDER.index(a.camera)}"]
  fx, fy, cx, cy = c["intrinsics"]
  K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
  D = np.array(c["distortion_coeffs"], dtype=np.float64)
  R_ci = np.array(c["T_cam_imu"])[:3, :3]

  video = os.path.join(a.data, f"{a.prefix}_video_{a.camera}.mp4")
  pts = video_pts(video)
  print(f"{video}: {len(pts)} frames, {pts[-1]:.1f} s")
  rotvec, ok = visual_angular_velocity(video, K, D, a.scale, a.max_frames)
  n = len(rotvec)
  t_frame = pts[:n + 1]
  dt = np.diff(t_frame)
  w_cam = -rotvec / dt[:, None]  # r_{k+1} = R r_k with R = exp(-w dt)
  print(f"visual rotation estimated for {ok.sum()}/{n} frame pairs, "
        f"median |w| {np.degrees(np.median(np.linalg.norm(w_cam[ok], axis=1))):.1f} deg/s")

  con = sqlite3.connect(os.path.join(a.data, f"{a.prefix}_imu_right.db"))
  g = np.array(con.execute("select timestamp, x, y, z from gyro_data order by timestamp").fetchall(), dtype=np.float64)
  con.close()
  t_imu = g[:, 0] * 1e-9
  w_imu = np.radians(g[:, 1:] / meta["imu_right_gyro_lsb_per_dps"])
  # cumulative integral so the gyro can be averaged exactly over each frame interval
  I = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (w_imu[1:] + w_imu[:-1]) * np.diff(t_imu)[:, None], 0)])

  def gyro_in_camera(t0):
    ta, tb = t_frame[:-1] + t0, t_frame[1:] + t0
    Ia = np.stack([np.interp(ta, t_imu, I[:, k]) for k in range(3)], 1)
    Ib = np.stack([np.interp(tb, t_imu, I[:, k]) for k in range(3)], 1)
    return ((Ib - Ia) / (tb - ta)[:, None]) @ R_ci.T

  def score(t0):
    inside = (t_frame[:-1] + t0 >= t_imu[0]) & (t_frame[1:] + t0 <= t_imu[-1]) & ok
    if inside.mean() < 0.8:
      return -np.inf
    wg = gyro_in_camera(t0)[inside]
    wv = w_cam[inside]
    return np.sum(wg * wv) / np.sqrt(np.sum(wg ** 2) * np.sum(wv ** 2))

  lo = t_imu[0] - t_frame[0] - a.search
  hi = t_imu[-1] - t_frame[n] + a.search
  grid = np.arange(lo, hi, 0.005)
  scores = np.array([score(t) for t in grid])
  i = int(np.nanargmax(scores))
  fine = np.arange(grid[i] - 0.01, grid[i] + 0.01, 0.0002)
  fs = np.array([score(t) for t in fine])
  t0 = float(fine[np.argmax(fs)])
  far = np.abs(grid - grid[i]) > 0.3
  runner_up = float(np.nanmax(np.where(far & np.isfinite(scores), scores, np.nan)))

  inside = (t_frame[:-1] + t0 >= t_imu[0]) & (t_frame[1:] + t0 <= t_imu[-1]) & ok
  # gyro bias in the IMU frame: gyro minus the visual rotation rate expressed in the IMU frame
  diff = (gyro_in_camera(t0) - w_cam)[inside] @ R_ci  # camera -> IMU frame (rows)
  bias = np.median(diff, axis=0)
  for _ in range(3):  # trimmed mean around the median
    keep = np.linalg.norm(diff - bias, axis=1) < np.radians(5)
    bias = diff[keep].mean(0)
  resid = np.degrees(np.linalg.norm(gyro_in_camera(t0)[inside] - w_cam[inside], axis=1))
  resid_b = np.degrees(np.linalg.norm(gyro_in_camera(t0)[inside] - bias @ R_ci.T - w_cam[inside], axis=1))
  print(f"t0 = {t0:.4f} s  (correlation {fs.max():.4f}, best elsewhere {runner_up:.4f})")
  print(f"gyro bias = {np.round(bias, 5)} rad/s = {np.round(np.degrees(bias), 3)} deg/s  ({keep.sum()} frame pairs)")
  print(f"angular velocity residual gyro vs vision: median {np.median(resid):.2f} deg/s, "
        f"{np.median(resid_b):.2f} deg/s after removing the bias")
  if a.out:
    json.dump(dict(prefix=a.prefix, t0=t0, correlation=float(fs.max()), runner_up=runner_up,
                   gyro_bias_rad_s=bias.tolist(), residual_median_deg_s=float(np.median(resid_b)), frames=int(n)),
              open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
