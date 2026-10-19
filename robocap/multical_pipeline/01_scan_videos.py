#!/usr/bin/env python
"""Scan the 6 synchronized videos for the ChArUco board.

For every `--step`-th frame of each camera, records the number of detected corners,
board sharpness and image-grid occupancy. The result is used by 02_select_extract.py
to choose which frames to extract for multical.

Usage:
  python 01_scan_videos.py --video_dir .. --out work/scan.npz --step 2
"""
import argparse
import os
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
from tqdm import tqdm

from charuco_detect import VIEWS, VIDEO_PATTERN, load_board_config, make_detector, board_sharpness, occupancy

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = (8, 5)  # occupancy grid (x, y) used for intrinsic coverage


def scan_video(view, position, video_dir, board_cfg, step):
  cv2.setNumThreads(1)
  detect = make_detector(board_cfg)
  cap = cv2.VideoCapture(os.path.join(video_dir, VIDEO_PATTERN.format(view=view)))
  assert cap.isOpened(), f"cannot open video for {view}"
  num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  image_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

  frames, counts, sharpness, occ = [], [], [], []
  bar = tqdm(total=num_frames, desc=f"{view:12s}", position=position, leave=True)
  i = 0
  while True:
    if i % step == 0:
      ok, image = cap.read()
      if not ok:
        break
      gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
      corners, ids = detect(gray)
      frames.append(i)
      if ids is None:
        counts.append(0); sharpness.append(0.0); occ.append(np.zeros(GRID[0] * GRID[1], dtype=bool))
      else:
        counts.append(len(ids))
        sharpness.append(board_sharpness(gray, corners))
        occ.append(occupancy(corners, image_size, GRID))
    elif not cap.grab():
      break
    i += 1
    bar.update(1)
  bar.close()

  return dict(frames=np.array(frames), counts=np.array(counts, dtype=np.int16),
    sharpness=np.array(sharpness, dtype=np.float32), occupancy=np.array(occ),
    image_size=np.array(image_size), num_frames=i)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--video_dir", default=os.path.dirname(HERE), help="directory with robocap_*_video_<view>.mp4")
  parser.add_argument("--board", default=os.path.join(HERE, "charuco_12x9.yaml"))
  parser.add_argument("--out", default=os.path.join(HERE, "work", "scan.npz"))
  parser.add_argument("--step", type=int, default=2, help="scan every n-th frame")
  parser.add_argument("--min_points", type=int, default=20, help="only used for the printed summary")
  args = parser.parse_args()

  _, board_cfg = load_board_config(args.board)
  f = partial(scan_video, video_dir=args.video_dir, board_cfg=board_cfg, step=args.step)
  with Pool(len(VIEWS)) as pool:
    results = pool.starmap(f, [(v, i) for i, v in enumerate(VIEWS)])

  lengths = {v: r["num_frames"] for v, r in zip(VIEWS, results)}
  if len(set(lengths.values())) != 1:
    print(f"WARNING: videos have different frame counts {lengths}, truncating to shortest")
  n = min(len(r["frames"]) for r in results)

  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  np.savez_compressed(args.out,
    views=np.array(VIEWS),
    frames=results[0]["frames"][:n],
    counts=np.stack([r["counts"][:n] for r in results]),
    sharpness=np.stack([r["sharpness"][:n] for r in results]),
    occupancy=np.stack([r["occupancy"][:n] for r in results]),
    image_size=np.stack([r["image_size"] for r in results]),
    grid=np.array(GRID), step=args.step)
  print(f"\nWrote {args.out} ({n} sampled frames, step {args.step})")

  seen = np.stack([r["counts"][:n] for r in results]) >= args.min_points
  print(f"\nFrames with >= {args.min_points} corners (diagonal) and co-visible pairs:")
  print(" " * 12 + "".join(f"{v:>12s}" for v in VIEWS))
  for i, v in enumerate(VIEWS):
    print(f"{v:12s}" + "".join(f"{(seen[i] & seen[j]).sum():12d}" for j in range(len(VIEWS))))


if __name__ == "__main__":
  main()
