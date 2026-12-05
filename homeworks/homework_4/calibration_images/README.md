# HW4 photo captures

- `cal_caps/` contains 59 checkerboard calibration photos. The pattern has 9 × 6 inner corners.
- `aruco_caps/` contains 11 photos of ArUco marker ID 0 (`DICT_4X4_50`). Sort by filename to get capture order. Each consecutive photo is 3 inches apart. The first photo is the 0-inch reference and the last is 30 inches from the start along the measured path.

Run [hw4.ipynb](../hw4.ipynb) from `homeworks/homework_4` to calibrate the camera, estimate motion, and compare the estimates with the recorded spacing. The notebook estimates the printed marker side from the early frames because its measured length is unknown. If you measure it later, enter the black-square side in inches, excluding the white margin.
