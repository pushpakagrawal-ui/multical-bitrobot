#!/usr/bin/env python
"""Compare multical results for different camera models (work/calib_<model>/).

Prints per-camera reprojection RMS (inliers), inlier fraction, and the relative camera
geometry (baseline in mm and rotation angle in degrees to the master camera), which
should be physically plausible and consistent across models.

Usage:
  python 04_compare_models.py                    # all work/calib_* found
  python 04_compare_models.py fisheye rational
"""
import argparse
import glob
import json
import os

import numpy as np
from multical.workspace import Workspace

HERE = os.path.dirname(os.path.abspath(__file__))


def per_camera_errors(calib):
  errors = np.linalg.norm(calib.reprojected.points - calib.point_table.points, axis=-1)
  valid, inliers = calib.valid, calib.inliers
  stats = []
  for c in range(errors.shape[0]):
    e = errors[c][inliers[c]]
    stats.append(dict(
      rms=float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan"),
      median=float(np.median(e)) if e.size else float("nan"),
      n=int(e.size),
      inlier_frac=float(inliers[c].sum() / max(valid[c].sum(), 1))))
  return stats


def relative_geometry(calib_json):
  out = {}
  for name, t in calib_json["camera_poses"].items():
    R, T = np.array(t["R"]), np.array(t["T"])
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    out[name] = (np.linalg.norm(T) * 1000, angle)
  return out


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("models", nargs="*", help="model names (default: all work/calib_*)")
  parser.add_argument("--work", default=os.path.join(HERE, "work"))
  args = parser.parse_args()

  models = args.models or sorted(os.path.basename(d)[len("calib_"):]
                                 for d in glob.glob(os.path.join(args.work, "calib_*")))
  assert models, f"no calib_* directories in {args.work}"

  for model in models:
    d = os.path.join(args.work, f"calib_{model}")
    ws = Workspace.load(os.path.join(d, "calibration.pkl"))
    calib = ws.latest_calibration
    with open(os.path.join(d, "calibration.json")) as f:
      calib_json = json.load(f)

    print(f"\n=== {model} ===")
    print(f"{'camera':12s} {'rms px':>8s} {'median':>8s} {'points':>8s} {'inliers':>8s}  dist")
    for name, s in zip(ws.names.camera, per_camera_errors(calib)):
      dist = np.array(calib_json["cameras"][name]["dist"]).ravel()
      print(f"{name:12s} {s['rms']:8.3f} {s['median']:8.3f} {s['n']:8d} {s['inlier_frac']:8.1%}  "
            f"{np.array2string(dist, precision=3, suppress_small=True)}")

    print(f"\n{'relative pose':28s} {'baseline mm':>12s} {'angle deg':>10s}")
    for name, (baseline, angle) in relative_geometry(calib_json).items():
      print(f"{name:28s} {baseline:12.1f} {angle:10.2f}")


if __name__ == "__main__":
  main()
