"""ChArUco detection shared by the pipeline scripts.

Reads the board definition from the multical board yaml so both use the same config.
Works with the legacy cv2.aruco API (OpenCV <= 4.6, as in the multical env) and the
new CharucoDetector API (OpenCV >= 4.7).
"""
import cv2
import numpy as np
import yaml

VIEWS = ["left", "left_front", "left_eye", "right", "right_front", "right_eye"]
VIDEO_PATTERN = "robocap_segment1_video_{view}.mp4"


def load_board_config(path):
  with open(path) as f:
    cfg = yaml.safe_load(f)
  boards = cfg["boards"]
  assert len(boards) == 1, f"expected a single board in {path}, got {list(boards)}"
  (name, board), = boards.items()
  assert board["_type_"] == "charuco", f"{name}: only charuco boards supported"
  return name, board


def make_detector(board_cfg):
  """Returns detect(gray) -> (corners [N,2] float32, ids [N] int) or (None, None)."""
  squares_x, squares_y = board_cfg["size"]
  dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + board_cfg["aruco_dict"]))
  square, marker = board_cfg["square_length"], board_cfg["marker_length"]

  if hasattr(cv2.aruco, "CharucoDetector"):
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), square, marker, dictionary)
    detector = cv2.aruco.CharucoDetector(board)

    def detect(gray):
      corners, ids, _, _ = detector.detectBoard(gray)
      if ids is None or len(ids) == 0:
        return None, None
      return corners.reshape(-1, 2), ids.ravel()
  else:
    board = cv2.aruco.CharucoBoard_create(squares_x, squares_y, square, marker, dictionary)
    params = cv2.aruco.DetectorParameters_create()

    def detect(gray):
      marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
      if marker_ids is None or len(marker_ids) == 0:
        return None, None
      n, corners, ids = cv2.aruco.interpolateCornersCharuco(marker_corners, marker_ids, gray, board)
      if ids is None or n == 0:
        return None, None
      return corners.reshape(-1, 2), ids.ravel()

  return detect


def board_sharpness(gray, corners, margin=20):
  """Variance of the Laplacian inside the bounding box of the detected corners."""
  h, w = gray.shape
  x0, y0 = np.maximum(corners.min(0).astype(int) - margin, 0)
  x1, y1 = np.minimum(corners.max(0).astype(int) + margin, [w, h])
  if x1 - x0 < 8 or y1 - y0 < 8:
    return 0.0
  return float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())


def occupancy(corners, image_size, grid):
  """Boolean [gy * gx] mask of image grid cells containing detected corners."""
  (w, h), (gx, gy) = image_size, grid
  cx = np.clip((corners[:, 0] / w * gx).astype(int), 0, gx - 1)
  cy = np.clip((corners[:, 1] / h * gy).astype(int), 0, gy - 1)
  mask = np.zeros(gx * gy, dtype=bool)
  mask[cy * gx + cx] = True
  return mask
