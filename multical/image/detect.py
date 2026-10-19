from functools import partial
import os.path as path
import cv2

from multiprocessing import Pool                                          

import numpy as np
from multical.camera import  stereo_calibrate
from multical.threading import parmap_lists

from structs.struct import transpose_structs, struct, filter_none

def load_image(filename):
  assert path.isfile(filename), f"load_image: file {filename} does not exist"

  image = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
  assert image is not None, f"load_image: could not read {filename}"
  return image

  

def common_image_size(images):
  image_shape = images[0].shape
  h, w, *_ = image_shape

  assert all([image.shape == image_shape for image in images])
  return (w, h)


def prefix_filenames(filenames, prefix=None):
    if prefix is None:
      return filenames
    return [[path.join(prefix, file) for file in camera_files]
      for camera_files in filenames]

def load_images(filenames, prefix=None, **map_options):
    return parmap_lists(load_image, prefix_filenames(filenames, prefix), **map_options)

def image_sizes(filenames, prefix=None):
  """ Image size (w, h) per camera, read from the first image of each camera """
  return [common_image_size([load_image(camera_files[0])])
    for camera_files in prefix_filenames(filenames, prefix)]

def detect_image(image, boards):
  return [board.detect(image) for board in boards]

def detect_images(boards, images, **map_options):
  detect = partial(detect_image, boards=boards)
  return parmap_lists(detect, images, **map_options, pool=Pool)

def detect_image_file(filename, boards):
  return detect_image(load_image(filename), boards)

def detect_image_files(boards, filenames, prefix=None, **map_options):
  """ Load and detect inside the workers, so images are never all held in memory """
  detect = partial(detect_image_file, boards=boards)
  return parmap_lists(detect, prefix_filenames(filenames, prefix), **map_options, pool=Pool)


def intersect_detections(board, d1, d2):
  ids, inds1, inds2 = np.intersect1d(d1.ids, d2.ids, return_indices=True)

  if len(ids) > 0:
    return struct(points1 = d1.corners[inds1], points2 = d2.corners[inds2], 
      object_points = board.points[ids], ids=ids)
  else:
    return None

def stereo_calibrate_detections(detections, board, cameras, i, j, **kwargs):
  matching = [intersect_detections(board, d1, d2) 
    for d1, d2 in zip(detections[i], detections[j])]

  matching_frames = transpose_structs(filter_none(matching))
  return stereo_calibrate((cameras[i], cameras[j]), matching_frames, **kwargs)  
  


      
