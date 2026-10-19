# Robocap 6-camera calibration with multical

Cameras: `left`, `left_front`, `left_eye`, `right`, `right_front`, `right_eye` (1920x1080, 30 fps, synchronized).
`left_front`/`right_front` and `left_eye`/`right_eye` are the stereo pairs; `left` and `right`
never see the board at the same time but are linked through the stereo cameras.

Board: ChArUco 9x12 squares, 30 mm squares, 22 mm markers, DICT_5X5 -> `charuco_12x9.yaml`
(OpenCV sees it as 12 columns x 9 rows).

Lenses are wide-angle: use the **fisheye** model. `rational` diverges on these cameras.

## Steps

```bash
./00_setup_env.sh                    # conda env 'multical' (opencv-contrib 4.6, numpy 1.23)
conda activate multical
export PYTHONNOUSERSITE=1            # keep ~/.local packages out of the env

python 01_scan_videos.py --step 2    # -> work/scan.npz   (board detections per frame)
python 02_select_extract.py --dry_run          # check the selection summary
python 02_select_extract.py --num_frames 400   # -> work/images/<camera>/frame_XXXXX.jpg
./03_calibrate.sh fisheye            # -> work/calib_fisheye/calibration.json
python 04_compare_models.py          # per-camera RMS + relative camera geometry
```

Visualize: `multical vis --workspace_file work/calib_fisheye/calibration.pkl`
(needs `pip install multical[interactive]`).

## Output

`work/calib_fisheye/calibration.json`: per camera `K`, `dist` (4 Kannala-Brandt coefficients for
`cv2.fisheye`) and `R`, `T` of each camera relative to the master (`left_front` by default, set
`MASTER=...`). Poses named `<cam>_to_left_front` map points from the master camera frame into `<cam>`.
Note the json `model` field says `standard` for fisheye cameras too; 4 dist coefficients means fisheye.
