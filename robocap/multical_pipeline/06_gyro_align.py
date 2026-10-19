#!/usr/bin/env python
"""Align the gyroscopes with the camera rig rotation from the multical calibration.

For pairs of calibrated frames (i, j) close in time, the camera rotation
  dR_cam = R_i R_j^T            (R_t: board -> camera rotation at frame t)
must equal the gyro rotation integrated over the same interval, expressed in the camera:
  dR_cam = R_ci dR_imu R_ci^T,  dR_imu = prod Exp((s * counts - b) dt)
Estimated per IMU:
  t0    time offset, t_imu = t_video + t0   (video pts -> IMU clock, seconds)
  s     gyro scale (raw counts -> rad/s), reported as LSB per deg/s
  b     gyro bias (rad/s)
  R_ci  rotation IMU -> camera (for the reference camera, then all cameras via the rig)

Stages: coarse t0 by correlating rotation angles, scale from the angle ratio, R_ci by
Kabsch on rotation vectors (log(R A R^T) = R log(A)), then joint least squares.

Usage:
  python 06_gyro_align.py [--calib work/calib_fisheye] [--factory <kalibr results dir>]
"""
import argparse
import json
import os
import sqlite3
import subprocess

import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMUS = {"imu_right": "robocap_segment1_imu_right.db", "imu_left": "robocap_segment1_imu_left.db"}
# ICM-42688-P gyro full scale ranges (deg/s) and sensitivity (LSB per deg/s)
GYRO_SENSITIVITY = {2000: 16.4, 1000: 32.8, 500: 65.5, 250: 131.0, 125: 262.0, 62.5: 524.3, 31.25: 1048.6, 15.625: 2097.2}
FACTORY_RUNS = {"imus_cam_l_extrinsic": ["left"], "imus_cam_r_extrinsic": ["right"],
                "imus_cam_lr_front_extrinsic": ["left_front", "right_front"],
                "imus_cam_lr_eye_extrinsic": ["left_eye", "right_eye"]}


# ---------------------------------------------------------------- quaternions (w, x, y, z)

@njit(cache=True)
def integrate_gyro(t, w):
  """ Orientation q_k (IMU frame at t_k -> frame at t_0) by midpoint integration of w [N,3] rad/s """
  n = t.shape[0]
  q = np.zeros((n, 4))
  q[0, 0] = 1.0
  for k in range(n - 1):
    dt = t[k + 1] - t[k]
    wx, wy, wz = 0.5 * (w[k] + w[k + 1]) * dt
    a = np.sqrt(wx * wx + wy * wy + wz * wz)
    if a > 1e-12:
      s = np.sin(0.5 * a) / a
      dw, dx, dy, dz = np.cos(0.5 * a), wx * s, wy * s, wz * s
    else:
      dw, dx, dy, dz = 1.0, 0.5 * wx, 0.5 * wy, 0.5 * wz
    pw, px, py, pz = q[k]
    q[k + 1, 0] = pw * dw - px * dx - py * dy - pz * dz
    q[k + 1, 1] = pw * dx + px * dw + py * dz - pz * dy
    q[k + 1, 2] = pw * dy - px * dz + py * dw + pz * dx
    q[k + 1, 3] = pw * dz + px * dy - py * dx + pz * dw
    q[k + 1] /= np.sqrt(np.sum(q[k + 1] ** 2))
  return q


def interp_quat(t_samples, q, t):
  """ Normalised linear interpolation of the orientation track at times t """
  k = np.clip(np.searchsorted(t_samples, t) - 1, 0, len(t_samples) - 2)
  a = ((t - t_samples[k]) / (t_samples[k + 1] - t_samples[k]))[:, None]
  q0, q1 = q[k], q[k + 1]
  q1 = np.where(np.sum(q0 * q1, 1, keepdims=True) < 0, -q1, q1)
  out = (1 - a) * q0 + a * q1
  return out / np.linalg.norm(out, axis=1, keepdims=True)


def relative_imu_rotations(t_imu, q, ti, tj):
  """ dR_imu = R(ti)^T R(tj) as scipy Rotations """
  qi, qj = interp_quat(t_imu, q, ti), interp_quat(t_imu, q, tj)
  Ri = Rotation.from_quat(qi[:, [1, 2, 3, 0]])
  Rj = Rotation.from_quat(qj[:, [1, 2, 3, 0]])
  return Ri.inv() * Rj


# ---------------------------------------------------------------- data

def load_gyro(db_path):
  con = sqlite3.connect(db_path)
  rows = np.array(con.execute("select timestamp, x, y, z from gyro_data order by timestamp").fetchall(), dtype=np.float64)
  con.close()
  t, keep = np.unique(rows[:, 0], return_index=True)
  return t * 1e-9, rows[keep, 1:]


def video_frame_times(video):
  out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout
  return np.sort(np.array([float(x) for x in out.split() if x.strip()]))


def camera_rotations(calib_dir, reference):
  """ Per-frame board -> camera rotation for the reference camera, from the multical workspace """
  from multical.workspace import Workspace
  ws = Workspace.load(os.path.join(calib_dir, "calibration.pkl"))
  calib = ws.latest_calibration
  cams = list(ws.names.camera)
  frames = np.array([int(os.path.splitext(n)[0].split("_")[-1]) for n in ws.names.image])
  P_cam = calib.camera_poses.pose_table.poses[cams.index(reference)]
  frame_poses = calib.motion.pose_table
  R = np.array([(P_cam @ P)[:3, :3] for P in frame_poses.poses])
  # rig -> each camera rotation, to transfer R_ci to all cameras
  cam_R = {k: calib.camera_poses.pose_table.poses[i][:3, :3] for i, k in enumerate(cams)}
  return frames[frame_poses.valid], R[frame_poses.valid], cam_R


def frame_pairs(frames, max_gap):
  pairs = [(i, j) for i in range(len(frames)) for j in range(i + 1, len(frames))
           if frames[j] - frames[i] <= max_gap]
  return np.array(pairs)


# ---------------------------------------------------------------- estimation

def coarse_offset(t_imu, q, t_frames, R_cam, pairs, t0_range, step):
  """ Correlate rotation angles of camera and gyro over a grid of offsets """
  ang_cam = (Rotation.from_matrix(R_cam[pairs[:, 0]]) * Rotation.from_matrix(R_cam[pairs[:, 1]]).inv()).magnitude()
  best = (-np.inf, None)
  grid = np.arange(t0_range[0], t0_range[1], step)
  scores = np.full(len(grid), np.nan)
  for n, t0 in enumerate(grid):
    ti, tj = t_frames[pairs[:, 0]] + t0, t_frames[pairs[:, 1]] + t0
    ok = (ti > t_imu[0]) & (tj < t_imu[-1])
    if ok.mean() < 0.9:
      continue
    ang_imu = relative_imu_rotations(t_imu, q, ti[ok], tj[ok]).magnitude()
    scores[n] = np.corrcoef(ang_cam[ok], ang_imu)[0, 1]
    if scores[n] > best[0]:
      best = (scores[n], t0)
  return best[1], best[0], grid, scores


def kabsch(a, b):
  """ R minimising |b - R a| for row vectors """
  U, _, Vt = np.linalg.svd(b.T @ a)
  D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
  return U @ D @ Vt


def residuals(x, t_imu, counts, t_frames, dR_cam, pairs):
  t0, log_s = x[0], x[1]
  R_ci = Rotation.from_rotvec(x[2:5])
  bias = x[5:8]
  q = integrate_gyro(t_imu, counts * np.exp(log_s) - bias)
  dR_imu = relative_imu_rotations(t_imu, q, t_frames[pairs[:, 0]] + t0, t_frames[pairs[:, 1]] + t0)
  predicted = R_ci * dR_imu * R_ci.inv()
  return (dR_cam.inv() * predicted).as_rotvec().ravel()


def align_imu(name, db, t_frames_all, frames, R_cam, args):
  t_imu, counts = load_gyro(db)
  t_frames = t_frames_all[frames]
  pairs = frame_pairs(frames, args.max_gap)
  dR_cam = Rotation.from_matrix(R_cam[pairs[:, 0]]) * Rotation.from_matrix(R_cam[pairs[:, 1]]).inv()
  print(f"\n=== {name}: {len(t_imu)} gyro samples at {1 / np.median(np.diff(t_imu)):.1f} Hz, "
        f"{len(frames)} posed frames, {len(pairs)} frame pairs (gap <= {args.max_gap} frames)")

  # 1. coarse time offset (scale does not change the correlation much)
  s_nominal = np.radians(1 / GYRO_SENSITIVITY[2000])
  q = integrate_gyro(t_imu, counts * s_nominal)
  video_len = t_frames_all[-1]
  t0_range = (t_imu[0] - args.search_margin, t_imu[-1] - video_len + args.search_margin)
  t0, corr, grid, scores = coarse_offset(t_imu, q, t_frames, R_cam, pairs, t0_range, args.coarse_step)
  assert t0 is not None, "no overlap between video and IMU timestamps for any offset"
  runner_up = np.nanmax(np.where(np.abs(grid - t0) > 0.2, scores, np.nan))
  print(f"coarse offset t0 = {t0:.3f} s (angle correlation {corr:.3f}, best elsewhere {runner_up:.3f})")

  # 2. gyro scale from the rotation angle ratio
  ti, tj = t_frames[pairs[:, 0]] + t0, t_frames[pairs[:, 1]] + t0
  dR_imu = relative_imu_rotations(t_imu, q, ti, tj)
  big = dR_cam.magnitude() > np.radians(5)
  s = s_nominal * np.median(dR_cam.magnitude()[big] / dR_imu.magnitude()[big])
  q = integrate_gyro(t_imu, counts * s)
  dR_imu = relative_imu_rotations(t_imu, q, ti, tj)

  # 3. rotation IMU -> camera from rotation vectors
  R_ci = kabsch(dR_imu.as_rotvec()[big], dR_cam.as_rotvec()[big])

  # 4. joint refinement
  x0 = np.concatenate([[t0, np.log(s)], Rotation.from_matrix(R_ci).as_rotvec(), np.zeros(3)])
  r0 = residuals(x0, t_imu, counts, t_frames, dR_cam, pairs).reshape(-1, 3)
  fit = least_squares(residuals, x0, args=(t_imu, counts, t_frames, dR_cam, pairs), loss="soft_l1",
                      f_scale=np.radians(1.0), x_scale=[1e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3],
                      diff_step=1e-6)
  r = fit.fun.reshape(-1, 3)
  err0, err = np.degrees(np.linalg.norm(r0, axis=1)), np.degrees(np.linalg.norm(r, axis=1))

  t0, s = fit.x[0], np.exp(fit.x[1])
  R_ci, bias = Rotation.from_rotvec(fit.x[2:5]).as_matrix(), fit.x[5:8]
  lsb_per_dps = 1 / np.degrees(s)
  nearest = min(GYRO_SENSITIVITY.items(), key=lambda kv: abs(np.log(kv[1] / lsb_per_dps)))

  # uncertainty from the Gauss-Newton approximation
  J = fit.jac
  dof = max(len(fit.fun) - len(fit.x), 1)
  sigma2 = np.sum(fit.fun ** 2) / dof
  try:
    cov = np.linalg.inv(J.T @ J) * sigma2
    std = np.sqrt(np.diag(cov))
  except np.linalg.LinAlgError:
    std = np.full(len(fit.x), np.nan)

  print(f"rotation residual per pair: before refine median {np.median(err0):.3f} deg, "
        f"after median {np.median(err):.3f} deg, p90 {np.percentile(err, 90):.3f} deg")
  print(f"time offset t0 = {t0:.5f} s (+/- {std[0] * 1000:.2f} ms)   [t_imu = t_video_pts + t0]")
  print(f"gyro scale = {lsb_per_dps:.2f} LSB per deg/s (+/- {lsb_per_dps * std[1]:.2f}), "
        f"nearest ICM-42688-P setting: +/-{nearest[0]} dps = {nearest[1]} LSB/dps "
        f"({100 * (lsb_per_dps / nearest[1] - 1):+.2f}%)")
  print(f"gyro bias = {np.round(np.degrees(bias), 4)} deg/s")
  print(f"R_imu->{args.reference} =\n{np.round(R_ci, 4)}  (+/- {np.degrees(np.max(std[2:5])):.3f} deg)")

  return dict(t0=t0, t0_std=std[0], gyro_scale_rad_per_count=s, gyro_lsb_per_dps=lsb_per_dps,
              gyro_nearest_setting_dps=nearest[0], gyro_bias_rad_s=bias.tolist(),
              R_ref_imu=R_ci.tolist(), rot_std_deg=float(np.degrees(np.max(std[2:5]))),
              residual_median_deg=float(np.median(err)), residual_p90_deg=float(np.percentile(err, 90)),
              pairs=int(len(pairs)))


def load_factory(path):
  import yaml
  out = {}
  for run, names in FACTORY_RUNS.items():
    f = os.path.join(path, run, f"{run}-camchain-imucam.yaml")
    if not os.path.isfile(f):
      continue
    y = yaml.safe_load(open(f))
    for i, n in enumerate(names):
      out[n] = np.array(y[f"cam{i}"]["T_cam_imu"])[:3, :3]
  imu_yaml = os.path.join(path, "imus_cam_lr_front_extrinsic", "imus_cam_lr_front_extrinsic-imu.yaml")
  T_i_b = np.array(yaml.safe_load(open(imu_yaml))["imu1"]["T_i_b"]) if os.path.isfile(imu_yaml) else None
  return out, T_i_b


def angle(R):
  return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--calib", default=os.path.join(HERE, "work", "calib_fisheye"))
  parser.add_argument("--data", default=DATA, help="directory with the imu .db files and videos")
  parser.add_argument("--reference", default="left_front", help="camera the rotation is estimated for")
  parser.add_argument("--video", default="robocap_segment1_video_left_front.mp4", help="video giving frame times")
  parser.add_argument("--max_gap", type=int, default=12, help="max frame gap for a pair (video frames)")
  parser.add_argument("--coarse_step", type=float, default=0.002, help="coarse offset grid step (s)")
  parser.add_argument("--search_margin", type=float, default=5.0, help="offset search margin (s)")
  parser.add_argument("--factory", default="/home/pushpak/Downloads/robocap_calibration_results/932a340670094523")
  parser.add_argument("--out", default=os.path.join(HERE, "work", "imu_align.json"))
  args = parser.parse_args()

  t_frames_all = video_frame_times(os.path.join(args.data, args.video))
  frames, R_cam, cam_R = camera_rotations(args.calib, args.reference)

  results = {}
  for name, db in IMUS.items():
    results[name] = align_imu(name, os.path.join(args.data, db), t_frames_all, frames, R_cam, args)

  # rotation IMU -> every camera through the rig: R_c_imu = R_c_rig R_rig_ref R_ref_imu
  R_rig_ref = cam_R[args.reference].T
  factory, T_i_b = load_factory(args.factory) if os.path.isdir(args.factory) else ({}, None)
  for name, res in results.items():
    R_ref_imu = np.array(res["R_ref_imu"])
    res["R_cam_imu"] = {c: (R @ R_rig_ref @ R_ref_imu).tolist() for c, R in cam_R.items()}
    if factory:
      print(f"\n{name}: rotation difference to factory T_cam_imu (factory reference IMU is imu_right = /imu_right_1)")
      for c, R_f in factory.items():
        print(f"  {c:12s} {angle(np.array(res['R_cam_imu'][c]) @ R_f.T):7.2f} deg")

  R_r, R_l = np.array(results["imu_right"]["R_ref_imu"]), np.array(results["imu_left"]["R_ref_imu"])
  R_right_left = R_r.T @ R_l  # imu_left -> imu_right
  print(f"\nimu_left -> imu_right rotation: {angle(R_right_left):.2f} deg, "
        f"time offset difference {1000 * (results['imu_left']['t0'] - results['imu_right']['t0']):.2f} ms")
  if T_i_b is not None:
    # Kalibr T_i_b of imu1 maps body(imu0) -> imu1, i.e. imu_right -> imu_left
    print(f"factory imu_right -> imu_left rotation {angle(T_i_b[:3, :3]):.2f} deg, "
          f"difference to ours {angle(R_right_left.T @ T_i_b[:3, :3].T):.2f} deg")

  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(dict(reference=args.reference, calib=args.calib, imus=results), f, indent=2)
  print(f"\nwrote {args.out}")


if __name__ == "__main__":
  main()
