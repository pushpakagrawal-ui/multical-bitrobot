#!/usr/bin/env python
"""Select calibration frames from the scan and extract them for multical.

Greedy selection, each pick maximises:
  - per-camera need      (cameras below --per_camera good views score higher)
  - per-pair need        (camera pairs co-seeing the board below --per_pair score higher;
                          this is what links left/right to the stereo pairs)
  - intrinsic coverage   (new image-grid cells covered by corners, per camera)
Frames within --min_gap of an already selected frame are suppressed, blurry board
views (below the --blur_quantile of that camera's sharpness) don't count.

Writes <out>/<view>/frame_XXXXX.jpg for every camera (same filenames across cameras,
as multical requires) plus <out>/selection.json.

Usage:
  python 02_select_extract.py --scan work/scan.npz --out work/images --num_frames 400
"""
import argparse
import itertools
import json
import os
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np

from charuco_detect import VIDEO_PATTERN

HERE = os.path.dirname(os.path.abspath(__file__))


def select_frames(scan, num_frames, min_points, blur_quantile, per_camera, per_pair, min_gap,
                  coverage_weight):
  counts, sharpness, occ, frames = scan["counts"], scan["sharpness"], scan["occupancy"], scan["frames"]
  num_cams = counts.shape[0]

  good = counts >= min_points
  for c in range(num_cams):
    if good[c].any():
      good[c] &= sharpness[c] >= np.quantile(sharpness[c][good[c]], blur_quantile)
  occ = occ & good[:, :, None]

  pairs = list(itertools.combinations(range(num_cams), 2))
  pair_good = np.stack([good[a] & good[b] for a, b in pairs])

  have_cam = np.zeros(num_cams)
  have_pair = np.zeros(len(pairs))
  covered = np.zeros((num_cams, occ.shape[2]), dtype=bool)
  available = good.any(0)
  selected = []

  while len(selected) < num_frames and available.any():
    cam_need = np.maximum(0, 1 - have_cam / per_camera)
    pair_need = np.maximum(0, 1 - have_pair / per_pair)
    coverage_gain = (occ & ~covered[:, None, :]).sum(2)  # [cams, frames]

    score = (cam_need @ good + pair_need @ pair_good
             + coverage_weight * coverage_gain.sum(0) / occ.shape[2]
             + 0.01 * good.sum(0))  # tie break: prefer more cameras
    score[~available] = -1

    t = int(np.argmax(score))
    if score[t] <= 0:
      break

    selected.append(t)
    have_cam += good[:, t]
    have_pair += pair_good[:, t]
    covered |= occ[:, t]
    available &= np.abs(frames - frames[t]) >= min_gap

  selected = np.array(sorted(selected), dtype=int)
  return selected, good, pairs, covered


def extract_video(view, frame_ids, video_dir, out_dir, quality):
  cv2.setNumThreads(1)
  cam_dir = os.path.join(out_dir, view)
  os.makedirs(cam_dir, exist_ok=True)

  cap = cv2.VideoCapture(os.path.join(video_dir, VIDEO_PATTERN.format(view=view)))
  assert cap.isOpened(), f"cannot open video for {view}"
  wanted, last = set(int(f) for f in frame_ids), max(frame_ids)
  written = 0
  for i in range(last + 1):
    if i in wanted:
      ok, image = cap.read()
      assert ok, f"{view}: failed to read frame {i}"
      cv2.imwrite(os.path.join(cam_dir, f"frame_{i:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
      written += 1
    else:
      assert cap.grab(), f"{view}: video ended at frame {i}"
  return written


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--scan", default=os.path.join(HERE, "work", "scan.npz"))
  parser.add_argument("--video_dir", default=os.path.dirname(HERE))
  parser.add_argument("--out", default=os.path.join(HERE, "work", "images"))
  parser.add_argument("--num_frames", type=int, default=400, help="maximum number of frames to select")
  parser.add_argument("--min_points", type=int, default=20, help="corners needed for a view to count")
  parser.add_argument("--blur_quantile", type=float, default=0.2, help="drop this fraction of blurriest views per camera")
  parser.add_argument("--per_camera", type=int, default=150, help="target good views per camera")
  parser.add_argument("--per_pair", type=int, default=60, help="target co-visible frames per camera pair")
  parser.add_argument("--min_gap", type=int, default=6, help="minimum spacing between selected frames (video frames)")
  parser.add_argument("--coverage_weight", type=float, default=2.0, help="weight of new image-area coverage")
  parser.add_argument("--jpeg_quality", type=int, default=95)
  parser.add_argument("--dry_run", action="store_true", help="only print the selection summary")
  args = parser.parse_args()

  scan = dict(np.load(args.scan))
  views = [str(v) for v in scan["views"]]

  selected, good, pairs, covered = select_frames(scan, args.num_frames, args.min_points,
    args.blur_quantile, args.per_camera, args.per_pair, args.min_gap, args.coverage_weight)
  frame_ids = scan["frames"][selected]

  g = good[:, selected]
  print(f"Selected {len(selected)} frames")
  print(f"\nGood views per camera and co-visible pairs in the selection:")
  print(" " * 12 + "".join(f"{v:>12s}" for v in views))
  for i, v in enumerate(views):
    print(f"{v:12s}" + "".join(f"{(g[i] & g[j]).sum():12d}" for j in range(len(views))))
  print("\nImage-grid coverage per camera:", {v: f"{c.mean():.0%}" for v, c in zip(views, covered)})
  print("Frames by number of cameras seeing the board:", np.bincount(g.sum(0), minlength=len(views) + 1).tolist())

  unlinked = [f"{views[a]}-{views[b]}" for (a, b) in pairs if (g[a] & g[b]).sum() == 0]
  print("Pairs never co-visible:", unlinked or "none")

  if args.dry_run:
    return

  os.makedirs(args.out, exist_ok=True)
  stale = [f for v in views if os.path.isdir(os.path.join(args.out, v))
           for f in os.listdir(os.path.join(args.out, v))]
  assert not stale, f"{args.out} already contains images, remove it first so the selection is consistent"

  f = partial(extract_video, frame_ids=frame_ids, video_dir=args.video_dir, out_dir=args.out,
              quality=args.jpeg_quality)
  with Pool(len(views)) as pool:
    written = pool.map(f, views)
  print("\nWritten:", dict(zip(views, written)))

  with open(os.path.join(args.out, "selection.json"), "w") as fp:
    json.dump(dict(
      frames=[int(i) for i in frame_ids],
      views=views,
      good_views={v: int(n) for v, n in zip(views, g.sum(1))},
      args=vars(args)), fp, indent=2)


if __name__ == "__main__":
  main()
