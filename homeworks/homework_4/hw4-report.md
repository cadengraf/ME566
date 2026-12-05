# Homework 4: Camera motion from an ArUco marker

## Capture and setup

Install the packages in [requirements.txt](../../requirements.txt) from the repository root. Run [hw4.ipynb](hw4.ipynb) from `homeworks/homework_4`, with the original photos in `calibration_images/cal_caps/` and `calibration_images/aruco_caps/`. The notebook uses [calibrate_camera.py](utils/calibrate_camera.py), [aruco_marker.py](utils/aruco_marker.py), [find_camera_motion.py](utils/find_camera_motion.py), and [motion_comparison.py](utils/motion_comparison.py).

I fixed a printed ArUco marker (ID 0, `DICT_4X4_50`) to a wall and took 11 photos, moving the camera 3 inches between exposures. The first photo is frame 0. The ten steps cover **30 inches (76.2 cm)** along the measured path, exceeding the 30 cm requirement. The [capture notes](calibration_images/README.md) describe the image folders.

To repeat the capture, generate and print marker 0 from the first notebook cell. Keep the white margin around the marker and mount it flat. Mark a straight 30-inch path at 3-inch intervals with a tape measure. Use the same point on the camera or its mount to line up each shot, and keep the marker fully visible. Take one photo at each mark, starting at zero, then sort the files by capture time. The recorded spacing is treated as displacement from frame 0 under the assumption that the camera moved along a straight line in the same direction.

For calibration, photograph the 9 × 6 inner-corner checkerboard from different positions and angles. Use the same camera, lens, zoom, and image resolution for the calibration and motion photos. Run all notebook cells in order. If you measure the printed black square, enter its side length in inches as `marker_side_in`, excluding the white margin. The reported run estimated the size from the early frames because the physical measurement was unavailable. See the [OpenCV ArUco detection tutorial](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) for marker generation and corner order.

OpenCV found the 9 × 6 checkerboard in 54 of 59 calibration photos. At 2992 × 2992 pixels, the calibration RMS reprojection error was **1.89 pixels**. The marker was detected in all 11 motion photos. The [notebook](hw4.ipynb) draws its outline and axes on the first motion photo. The marker frame starts at the center of the black square, with x right, y up, and z out of the wall.

![Frame 0 with the detected ArUco outline and coordinate axes](results/marker-frame-0.webp)

Frame 0 (`20261124_125055.jpg`) defines the reference camera pose. The crop shows the detected outline and projected axes in that photo.

## Estimate and compare motion

The four marker corners and the camera calibration give a pose for each photo. I combined the first marker pose with the inverse of each later pose to express camera motion in frame 0's coordinates. In that frame, x points right, y down, and z forward. I used the length of the translation vector as the displacement. Most of the estimated motion was to the right.

The printed marker side was unknown. I estimated it from frames 1–4 by fitting the distances to the recorded spacing, which gave **3.554 inches**. I used frames 5–10 to check that scale.

| Frame | Photo | Translation x, y, z (in) | Expected (in) | Estimated (in) | Error (in) | Use |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 0 | `20261124_125055.jpg` | (0.00, 0.00, 0.00) | 0 | 0.00 | 0.00 | Origin |
| 1 | `20261124_125114.jpg` | (2.18, -0.75, -0.02) | 3 | 2.30 | −0.70 | Scale fit |
| 2 | `20261124_125137.jpg` | (5.45, -0.83, -0.22) | 6 | 5.52 | −0.48 | Scale fit |
| 3 | `20261124_125157.jpg` | (8.72, -1.75, -0.53) | 9 | 8.91 | −0.09 | Scale fit |
| 4 | `20261124_125216.jpg` | (11.96, -3.22, -0.77) | 12 | 12.41 | +0.41 | Scale fit |
| 5 | `20261124_125232.jpg` | (18.89, -2.40, -0.38) | 15 | 19.05 | +4.05 | Comparison |
| 6 | `20261124_125242.jpg` | (22.89, -2.38, -0.08) | 18 | 23.02 | +5.02 | Comparison |
| 7 | `20261124_125251.jpg` | (25.85, -1.34, 0.31) | 21 | 25.88 | +4.88 | Comparison |
| 8 | `20261124_125300.jpg` | (29.32, -1.37, 0.64) | 24 | 29.36 | +5.36 | Comparison |
| 9 | `20261124_125311.jpg` | (31.00, -0.32, 0.46) | 27 | 31.00 | +4.00 | Comparison |
| 10 | `20261124_125323.jpg` | (33.33, -1.38, 0.45) | 30 | 33.36 | +3.36 | Comparison |

![Recorded spacing and estimated displacement across frames 0 through 10](results/displacement-comparison.webp)

The estimated distance increased in capture order, with most of the motion along positive x. For example, in frame 10 the camera was estimated to be 33.33 inches right, 1.38 inches up, and 0.45 inches forward relative to frame 0. The length of that displacement is 33.36 inches.

The final estimate was **33.36 inches (84.7 cm)**, about **11%** above the recorded 30 inches. All six comparison frames were overestimated, with a mean absolute error of **4.45 inches (11.3 cm)**. The comparison shows how well the estimated motion follows the recorded spacing. It does not quantify the uncertainty of the pose itself. Measuring the black square directly would give an independent scale for checking all ten steps.

## Equations used in the pipeline

### Calibrate the camera

I assigned the checkerboard corners coordinates $(a,b,0)$, with one unit between neighboring corners. For a point $X$ on the board, the camera predicts a pixel with

$$
\hat p=\Pi_{K,d}(RX+t).
$$

$R$ and $t$ place the board in the camera's coordinate frame. $\Pi_{K,d}$ divides by depth, applies lens distortion $d$, and uses the camera matrix $K$ to convert to pixels. OpenCV fits the camera parameters and the pose for each calibration photo by minimizing the squared distances between predicted pixels $\hat p_k$ and detected corners $p_k$. The reported RMS error is $\sqrt{\sum_k\|\hat p_k-p_k\|_2^2/N}$ over the $N$ retained corner observations.

I know where each corner should be on a flat checkerboard. I take photos from different angles and adjust the camera model until the predicted corners land near the ones detected in the photos.

### Find the marker and estimate its pose

I used the four outside corners of the black square. For a marker side of one unit, the coordinates in detector order are $(-1/2,1/2,0)$, $(1/2,1/2,0)$, $(1/2,-1/2,0)$, and $(-1/2,-1/2,0)$. With the calibration fixed, PnP fits the rotation $R_i$ and translation $t_i$ that make those corners project close to their detected locations in photo $i$.

I know the corners form a square. Their position and shape in the photo help estimate how the camera was angled and how far it was from the marker, in units of the marker's width.

### Express motion relative to the first photo

Let $T_i$ be the transform from marker coordinates to camera coordinates for photo $i$. The relative transform and displacement are

$$
T_{0\leftarrow i}=T_0T_i^{-1}
=\begin{bmatrix}
R_0R_i^\top & t_0-R_0R_i^\top t_i\\
0&1
\end{bmatrix},
\qquad
d_i=\|t_0-R_0R_i^\top t_i\|_2.
$$

$T_i^{-1}$ maps from the current camera back into the marker frame. $T_0$ maps from the marker into the first camera frame. The translation column gives the current camera position in that first frame, and its length gives the displacement.

The marker stays on the wall, which makes it a fixed reference. I use it to put each camera position on the same set of axes, then measure the straight-line distance back to where the camera started.

### Convert to inches and compare

The expected distance is $g_i=3i$ inches. With the marker size unknown, I fit the scale $s$ to frames 1–4 by minimizing $\sum_{i=1}^4(sd_i-g_i)^2$. The estimated distance $\hat g_i$ and the mean absolute error over frames 5–10 are

$$
s=\frac{\sum_{i=1}^4 d_i g_i}{\sum_{i=1}^4 d_i^2},
\qquad
\hat g_i=sd_i,
\qquad
\mathrm{MAE}=\frac{1}{6}\sum_{i=5}^{10}|\hat g_i-g_i|.
$$

At first, the distances are in marker widths. I use the known spacing of the first four steps to estimate how many inches one marker width represents. I then use that same conversion on the last six frames to see how closely the estimates match the recorded distances.

## OpenCV functions and parameters

| Call in the notebook workflow | What the parameters do |
| --- | --- |
| `imread(path, IMREAD_GRAYSCALE)` and `imread(path)` | Read calibration photos as grayscale and motion photos in BGR color. |
| `resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=INTER_AREA)` | Searches for the checkerboard at one-quarter size in both dimensions. |
| `findChessboardCornersSB(gray, (9, 6))` | Finds the 9 columns and 6 rows of inner checkerboard corners. |
| `cornerSubPix(gray, corners, (8, 8), (-1, -1), criteria)` | Refines the rescaled corners on the original image. The window half-size is 8 pixels, there is no dead zone, and refinement stops at 40 iterations or a change under 0.001 pixels. |
| `calibrateCamera(object_points, image_points, image_size, None, None, flags=CALIB_USE_LU)` | Fits intrinsics, distortion, and board poses from known board points and detected corners. OpenCV initializes the camera model and uses LU decomposition in the solver. |
| `getPredefinedDictionary(DICT_4X4_50)` and `generateImageMarker(dictionary, 0, 200)` | Selects the dictionary of 50 markers with 4 × 4 payloads and draws marker 0 at 200 pixels square. |
| `ArucoDetector(dictionary, parameters).detectMarkers(gray)` | Finds marker IDs and corners. `CORNER_REFINE_SUBPIX` refines the corners between pixel centers. |
| `solvePnP(corners_3d, corners_2d, K, d, flags=SOLVEPNP_ITERATIVE)` and `Rodrigues(rvec)` | Estimates the marker pose from the four corners and converts the rotation vector to a matrix. |
| `drawDetectedMarkers(image, corners, ids)` and `drawFrameAxes(image, K, d, rvec, tvec, 0.5, 7)` | Draws the marker outline and axes. Each axis is half a marker width and is drawn 7 pixels thick. |
| `cvtColor(image, code)` | Uses `COLOR_BGR2GRAY` before detection and `COLOR_BGR2RGB` to display the annotated motion photo. |
