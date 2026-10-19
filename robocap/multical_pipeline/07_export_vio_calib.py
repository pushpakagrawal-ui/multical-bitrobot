#!/usr/bin/env python
"""Export a 6-camera + 2-IMU calibration for VIO (Kalibr and OpenVINS yaml formats).

Sources:
  camera intrinsics, camera <-> camera extrinsics   multical   (work/calib_fisheye)
  IMU -> camera rotation, gyro scale, time offset   gyro align (work/imu_align.json)
  IMU position (translation)                        factory Kalibr eye run, averaged over
                                                    left_eye / right_eye (the factory run that
                                                    agrees with our calibration)
  IMU noise, imu_left <-> imu_right translation     factory Kalibr imu.yaml

Reference IMU is imu_right (factory imu0, /imu_right_1). Camera timestamps must be put on the
IMU clock as t = video_pts + t0 (t0 from imu_align.json), so timeshift_cam_imu is 0.
Raw IMU data must be converted to SI units first (gyro counts / gyro_lsb_per_dps -> deg/s,
accel counts / 8192 -> g).

Usage:
  python 07_export_vio_calib.py [--out work/vio_calib]
"""
import argparse
import json
import os

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORY = "/home/pushpak/Downloads/robocap_calibration_results/932a340670094523"
# cam0/cam1 and cam2/cam3 are the stereo pairs, cam4/cam5 the lateral cameras
ORDER = ["left_front", "right_front", "left_eye", "right_eye", "left", "right"]
TOPICS = {c: f"/cam0_{c}/image_raw" for c in ORDER}
OPPOSITE = {"left": "right", "right": "left"}
ACCEL_LSB_PER_G = 8192.0  # +/-4 g, checked from the gravity magnitude


def load_multical(calib_dir):
  with open(os.path.join(calib_dir, "calibration.json")) as f:
    d = json.load(f)
  poses = {}  # master -> camera
  for k, t in d["camera_poses"].items():
    M = np.eye(4); M[:3, :3] = t["R"]; M[:3, 3] = np.ravel(t["T"])
    poses[k.split("_to_")[0]] = M
  return d["cameras"], poses


def factory_imu_positions(factory):
  """ Position of the reference IMU origin in each camera frame, from the factory eye run """
  run = "imus_cam_lr_eye_extrinsic"
  y = yaml.safe_load(open(os.path.join(factory, run, f"{run}-camchain-imucam.yaml")))
  return {"left_eye": np.array(y["cam0"]["T_cam_imu"])[:3, 3], "right_eye": np.array(y["cam1"]["T_cam_imu"])[:3, 3]}


def factory_imu_yaml(factory):
  run = "imus_cam_lr_front_extrinsic"
  return yaml.safe_load(open(os.path.join(factory, run, f"{run}-imu.yaml")))


def rows(M):
  return [[float(v) for v in r] for r in np.asarray(M)]


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--calib", default=os.path.join(HERE, "work", "calib_fisheye"))
  parser.add_argument("--imu_align", default=os.path.join(HERE, "work", "imu_align.json"))
  parser.add_argument("--factory", default=FACTORY)
  parser.add_argument("--out", default=os.path.join(HERE, "work", "vio_calib"))
  args = parser.parse_args()

  cameras, poses = load_multical(args.calib)
  align = json.load(open(args.imu_align))
  imu_r, imu_l = align["imus"]["imu_right"], align["imus"]["imu_left"]

  # --- IMU position: factory eye run, expressed in left_eye and averaged over both eye cameras
  T_le_m = poses["left_eye"]
  T_re_m = poses["right_eye"]
  T_le_re = T_le_m @ np.linalg.inv(T_re_m)  # right_eye -> left_eye (ours)
  p = factory_imu_positions(args.factory)
  p_le_from_left = p["left_eye"]
  p_le_from_right = T_le_re[:3, :3] @ p["right_eye"] + T_le_re[:3, 3]
  p_imu_le = 0.5 * (p_le_from_left + p_le_from_right)
  print(f"IMU position in left_eye frame: via left_eye {np.round(p_le_from_left * 1000, 1)} mm, "
        f"via right_eye {np.round(p_le_from_right * 1000, 1)} mm, "
        f"disagreement {np.linalg.norm(p_le_from_left - p_le_from_right) * 1000:.1f} mm")

  # --- T_cam_imu for every camera: rotation from gyro alignment, translation from the IMU position
  T_cam_imu = {}
  for c in ORDER:
    T_c_le = poses[c] @ np.linalg.inv(T_le_m)
    T = np.eye(4)
    T[:3, :3] = np.array(imu_r["R_cam_imu"][c])
    T[:3, 3] = T_c_le[:3, :3] @ p_imu_le + T_c_le[:3, 3]
    T_cam_imu[c] = T

  # check: camera -> camera extrinsics implied by T_cam_imu vs multical (rotation from gyro can differ slightly)
  def ang(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
  print("\nconsistency of T_cam_imu chain with multical camera extrinsics:")
  for a, b in [("left_front", "right_front"), ("left_eye", "right_eye"), ("left_front", "left_eye"), ("left", "left_front")]:
    T_ab_imu = T_cam_imu[b] @ np.linalg.inv(T_cam_imu[a])
    T_ab_mc = poses[b] @ np.linalg.inv(poses[a])
    print(f"  {a:11s} -> {b:11s} rotation diff {ang(T_ab_imu[:3, :3] @ T_ab_mc[:3, :3].T):.3f} deg, "
          f"translation diff {np.linalg.norm(T_ab_imu[:3, 3] - T_ab_mc[:3, 3]) * 1000:.2f} mm")

  # compare with the factory IMU position seen from the front run
  run = "imus_cam_lr_front_extrinsic"
  yf = yaml.safe_load(open(os.path.join(args.factory, run, f"{run}-camchain-imucam.yaml")))
  print(f"\nIMU position in left_front: exported {np.round(T_cam_imu['left_front'][:3, 3] * 1000, 1)} mm, "
        f"factory front run {np.round(np.array(yf['cam0']['T_cam_imu'])[:3, 3] * 1000, 1)} mm")

  # --- IMUs: factory noise, imu_left extrinsic = our rotation + factory translation
  fimu = factory_imu_yaml(args.factory)
  R_ref_r, R_ref_l = np.array(imu_r["R_ref_imu"]), np.array(imu_l["R_ref_imu"])
  T_l_r = np.eye(4)  # imu_right (body) -> imu_left, Kalibr T_i_b convention
  T_l_r[:3, :3] = R_ref_l.T @ R_ref_r
  T_l_r[:3, 3] = np.array(fimu["imu1"]["T_i_b"])[:3, 3]

  def imu_entry(src, T_i_b, topic, align_res):
    return dict(T_i_b=rows(T_i_b),
                accelerometer_noise_density=float(src["accelerometer_noise_density"]),
                accelerometer_random_walk=float(src["accelerometer_random_walk"]),
                gyroscope_noise_density=float(src["gyroscope_noise_density"]),
                gyroscope_random_walk=float(src["gyroscope_random_walk"]),
                model="calibrated", rostopic=topic, time_offset=0.0, update_rate=200.0)

  imu_chain = dict(imu0=imu_entry(fimu["imu0"], np.eye(4), "/imu_right_1", imu_r),
                   imu1=imu_entry(fimu["imu1"], T_l_r, "/imu_left_2", imu_l))

  # --- camera chains
  kalibr, openvins = {}, {}
  for i, c in enumerate(ORDER):
    K = np.array(cameras[c]["K"])
    overlaps = [j for j, o in enumerate(ORDER) if o != c and o != OPPOSITE.get(c)]
    base = dict(camera_model="pinhole", distortion_model="equidistant",
                intrinsics=[float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
                distortion_coeffs=[float(v) for v in np.ravel(cameras[c]["dist"])],
                resolution=[int(v) for v in cameras[c]["image_size"]],
                cam_overlaps=overlaps, rostopic=TOPICS[c], timeshift_cam_imu=0.0)
    k = dict(T_cam_imu=rows(T_cam_imu[c]))
    if i > 0:
      k["T_cn_cnm1"] = rows(poses[c] @ np.linalg.inv(poses[ORDER[i - 1]]))
    kalibr[f"cam{i}"] = {**k, **base}
    openvins[f"cam{i}"] = {"T_imu_cam": rows(np.linalg.inv(T_cam_imu[c])), **base}

  os.makedirs(args.out, exist_ok=True)
  header = ("# Robocap 932a340670094523: multical cameras + gyro-aligned rotation + factory IMU translation/noise.\n"
            "# Camera timestamps on the IMU clock: t = video_pts + {:.5f} s. Reference IMU: imu_right (/imu_right_1).\n"
            .format(imu_r["t0"]))
  outputs = {"kalibr-camchain-imucam.yaml": kalibr, "kalibr-imu.yaml": imu_chain,
             "openvins-kalibr_imucam_chain.yaml": openvins, "openvins-kalibr_imu_chain.yaml": imu_chain}
  for name, data in outputs.items():
    with open(os.path.join(args.out, name), "w") as f:
      f.write(header)
      yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)

  meta = dict(camera_order=ORDER,
              time_offset_video_to_imu_s=imu_r["t0"],
              imu_right_gyro_lsb_per_dps=imu_r["gyro_lsb_per_dps"], imu_left_gyro_lsb_per_dps=imu_l["gyro_lsb_per_dps"],
              gyro_bias_rad_s=dict(imu_right=imu_r["gyro_bias_rad_s"], imu_left=imu_l["gyro_bias_rad_s"]),
              accel_lsb_per_g=ACCEL_LSB_PER_G,
              imu_position_in_left_eye_m=p_imu_le.tolist(),
              sources=dict(cameras=args.calib, rotation=args.imu_align, translation_and_noise=args.factory))
  with open(os.path.join(args.out, "vio_calib_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

  print("\nIMU position in each camera frame (|t| of T_cam_imu):")
  for c in ORDER:
    print(f"  {c:12s} {np.round(T_cam_imu[c][:3, 3] * 1000, 1)} mm  |t| = {np.linalg.norm(T_cam_imu[c][:3, 3]) * 1000:.0f} mm")
  print(f"\nwrote {args.out}: {', '.join(list(outputs) + ['vio_calib_meta.json'])}")


if __name__ == "__main__":
  main()
