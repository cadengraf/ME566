# Homework 5: 3D reconstruction from video

## Capture and calibration

I used five handheld clips of stationary objects. Each scan used the checkerboard video from its own folder. I sampled every 15th calibration frame and looked for a 9 × 6 grid of inner corners. Using that calibration for the object scans assumes the lens, zoom, and crop stayed consistent within each folder.

| Object videos | Calibration video | Processing size | Board views used | RMS reprojection error |
| --- | --- | ---: | ---: | ---: |
| `Object1.mp4`, `Object2.mp4`, `coke.mp4` | `CameraCalIPhone.mp4` | 406 × 720 | 57 of 75 sampled | 0.287 px |
| `additional_scan.mp4`, `car_scan.mp4` | `cal.mp4_fixed.mp4` | 540 × 960 | 66 of 72 sampled | 0.198 px |

Install the packages in [requirements.txt](../../requirements.txt) from the repository root. Keep the calibration and object clips in their original subfolders under `data/`. Run [hw5.ipynb](hw5.ipynb) from `homeworks/homework_5`. The notebook writes the figures and point clouds to `results/`. The measurements below describe the supplied exports. The workflow uses [video_calibration.py](utils/video_calibration.py), [scene_tracks.py](utils/scene_tracks.py), [scan_workflow.py](utils/scan_workflow.py), [reconstruction.py](utils/reconstruction.py), and [scan_outputs.py](utils/scan_outputs.py).

## Track features and reconstruct two views

I detected Shi–Tomasi corners and tracked them with pyramidal Lucas–Kanade optical flow. I dropped tracks with large patch errors or a backward tracking error of at least 0.8 pixels. Object outlines helped identify which tracks belong in the exported object clouds. Background points also helped estimate camera motion.

The notebook tested pairs 18, 30, 48, or 72 frames apart. It ranked usable pairs by the number of accepted object points times their median triangulation angle, capped at 10°. The selected frame numbers start at zero.

| Scan | Seed frames | Shared tracks | Object points | Median object triangulation angle |
| --- | ---: | ---: | ---: | ---: |
| `Object1.mp4` | 192, 210 | 432 | 82 | 12.3° |
| `Object2.mp4` | 672, 690 | 505 | 102 | 8.4° |
| `coke.mp4` | 432, 450 | 414 | 254 | 31.1° |
| `additional_scan.mp4` | 1200, 1218 | 330 | 305 | 9.8° |
| `car_scan.mp4` | 288, 306 | 526 | 378 | 9.9° |

OpenCV estimated the essential matrix with RANSAC and chose a relative pose with points in front of both cameras. I triangulated from the resulting pair of camera poses. The seed camera baseline is one unit, so the coordinates have arbitrary scale.

## Reconstruct across the video

I tracked each full clip and attempted to register every sixth frame, plus frames with manual outlines. PnP with RANSAC used existing 3D points and their image observations to estimate each new camera pose. It required at least six inliers and at least 25% of the available matches. The video pass used a 4-pixel reprojection threshold.

With the camera poses fixed, I added and refined points by stacking the linear triangulation equations from multiple views. For an observation $(u_i,v_i)$ in camera $P_i$, the two rows are $u_iP_{i,3}-P_{i,1}$ and $v_iP_{i,3}-P_{i,2}$. I solved for the homogeneous point with SVD and checked depth and reprojection error.

| Scan | Decoded frames | Registered keyframes | Local maps | Keyframes in map 0 | Object points in map 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Object1.mp4` | 864 | 148/148 | 3 | 78 | 140 |
| `Object2.mp4` | 892 | 153/153 | 4 | 83 | 191 |
| `coke.mp4` | 559 | 99/99 | 7 | 15 | 431 |
| `additional_scan.mp4` | 1280 | 216/217 | 5 | 82 | 408 |
| `car_scan.mp4` | 1798 | 303/305 | 8 | 30 | 409 |

When registration stalled, the pipeline started another local map. Each map has its own origin and scale. Map 0 uses the same coordinate system as the two-view reconstruction.

## Compare the results

For each object point shared by the two-view cloud and map 0, I projected both estimates into the same registered frames. The table gives the median of the per-point mean reprojection errors. These observations also helped fit the multi-view model, so the numbers describe agreement with the tracked images.

| Scan | Common object points | Two-view error | Multi-view error | Median 3D shift (seed baselines) |
| --- | ---: | ---: | ---: | ---: |
| `Object1.mp4` | 47 | 8.97 px | 7.71 px | 0.127 |
| `Object2.mp4` | 99 | 4.13 px | 2.85 px | 0.098 |
| `coke.mp4` | 236 | 4.26 px | 3.54 px | 0.011 |
| `additional_scan.mp4` | 295 | 1.16 px | 0.86 px | 0.019 |
| `car_scan.mp4` | 338 | 1.99 px | 1.56 px | 0.023 |

Map 0 contained more object points than the two-view cloud for each scan, and the median error fell in every comparison. The cabinet had the lowest multi-view error at **0.86 pixels**. The spray can still had **7.71 pixels** of error, and only 47 of its 82 two-view points were shared with map 0.

The clouds are sparse. More points appear on labels, corners, and textured surfaces where tracks are easier to follow. Smooth surfaces, reflections, and changing viewpoints leave gaps or break tracks.

## Result files

Each figure shows the tracked seed pair and both object clouds on common axes. The ZIP files contain the nonempty local object clouds and a frame coverage CSV.

| Scan | Figure | Two-view PLY | Video map 0 PLY | Local maps and frame coverage |
| --- | --- | --- | --- | --- |
| Spray can | [Figure](results/object1-comparison.svg) | [PLY](results/object1-two-view.ply) | [PLY](results/object1-video.ply) | [ZIP](results/object1-local-maps.zip) |
| Controller | [Figure](results/object2-comparison.svg) | [PLY](results/object2-two-view.ply) | [PLY](results/object2-video.ply) | [ZIP](results/object2-local-maps.zip) |
| Coke bottle | [Figure](results/coke-comparison.svg) | [PLY](results/coke-two-view.ply) | [PLY](results/coke-video.ply) | [ZIP](results/coke-local-maps.zip) |
| Electrical cabinet | [Figure](results/additional_scan-comparison.svg) | [PLY](results/additional_scan-two-view.ply) | [PLY](results/additional_scan-video.ply) | [ZIP](results/additional_scan-local-maps.zip) |
| RC truck | [Figure](results/car_scan-comparison.svg) | [PLY](results/car_scan-two-view.ply) | [PLY](results/car_scan-video.ply) | [ZIP](results/car_scan-local-maps.zip) |

![RC truck tracking and reconstruction](results/car_scan-comparison.svg)


## Equations used in the pipeline

### Calibrate the camera

As in HW4, the predicted pixel for a checkerboard point $X$ is $\hat p=\Pi_{K,d}(RX+t)$. Here $R$ and $t$ give the board pose, and $\Pi_{K,d}$ divides by depth, applies lens distortion, and converts to pixels. The calibration minimizes the sum of squared distances from the predicted pixels to the measured corners. For each board view, I compute the RMS corner error $e_v$. I drop views over $\max(0.6,2.5\operatorname{median}_v e_v)$ pixels and refit if at least ten views remain.

The checkerboard gives me a known pattern to compare against the video. I use it to learn how the camera turns locations in the scene into pixels. Views where the fitted camera model does a poor job of lining up the corners can be left out of the final fit.

### Track features

I pick corners with Shi–Tomasi, then use pyramidal Lucas–Kanade to find where each patch moved in the next frame. A forward estimate $\hat p_{k+1}$ is tracked back to $\hat p_k$. The track must pass the patch error cutoff and satisfy

$$
\|\hat p_k-p_k\|_2<0.8\ \text{pixels},
$$

where $p_k$ is its starting location. A tracked point is counted as an object feature if at least 75% of its votes from outlined frames place it inside the outline.

I follow small patches of texture from one frame to the next. To check a track, I follow it backward and see whether it returns to almost the same spot. The hand-drawn outlines help me choose which tracked points to show in the object cloud.

### Recover pose and depth from two views

For corresponding undistorted image points $\mathbf{x}_1$ and $\mathbf{x}_2$ in homogeneous normalized coordinates,

$$
\mathbf{x}_2^\top E\mathbf{x}_1=0,\qquad E=[\mathbf t]_\times R.
$$

$R$ and $\mathbf t$ describe the second camera relative to the first. The cross-product matrix $[\mathbf t]_\times$ represents crossing a vector with $\mathbf t$. The essential matrix constrains where the second observation can land given the first. RANSAC estimates $E$, and pose recovery selects a solution that places the triangulated points in front of both cameras. The camera matrices are $[I\mid 0]$ and $[R\mid\mathbf t]$, with $\|\mathbf t\|_2=1$. Candidate pairs are ranked by $n\min(\theta_{\mathrm{med}},10^\circ)$, where $n$ is the number of accepted object points and $\theta_{\mathrm{med}}$ is their median triangulation angle.

A point seen in two frames gives me two lines of sight. Once I know how the cameras were positioned, I can estimate where those lines meet. Frames with little movement give nearly parallel lines, so small tracking errors can make the depth estimate jump. I look for a pair with a useful change in viewpoint and plenty of matches.

### Register more views and triangulate points

For a known 3D point $X$, PnP estimates the pose $R_i,t_i$ of a new camera by bringing the predicted normalized point $\pi(R_iX+t_i)$ close to the observed one, with $\pi(x,y,z)=(x/z,y/z)$. RANSAC selects the inliers, then the pose is refined using them.

With the poses fixed, write $P_i=[R_i\mid t_i]$ and let $(u_i,v_i)$ be a normalized observation. To estimate a point $X_h$ in homogeneous coordinates, each view contributes

$$
(u_iP_{i,3}-P_{i,1})X_h=0,\qquad
(v_iP_{i,3}-P_{i,2})X_h=0.
$$

$P_{i,j}$ is row $j$ of the camera matrix. Stacking the rows gives $AX_h=0$. The right singular vector of $A$ with the smallest singular value gives $X_h$. Dividing by its last component gives the 3D coordinates. I check positive depth and reprojection error before keeping the point.

The first reconstruction gives me landmarks I can look for in later frames. Seeing enough landmarks tells me where the camera was. Once I have that camera pose, its view can help place new points or improve earlier ones. If I lose enough landmarks, I start a separate map from another pair of frames.

### Compare both reconstructions

For a shared point $X$ and its common set of observations $V$, let $e_i(X)$ be the distance in pixels between the projected point and the recorded feature in frame $i$. The point's mean error is

$$
\bar e(X)=\frac{1}{|V|}\sum_{i\in V}e_i(X).
$$

For each reconstruction I report the median of these means across shared points. The median 3D shift comes from $\|X_{\text{two-view}}-X_{\text{video}}\|_2$ for each shared ID, expressed in seed baseline units.

I take a point from each reconstruction and draw its predicted location on the same frames. The version that lands closer to the tracked feature agrees better with the video. I also measure how far the reconstruction moved the point in 3D.

## OpenCV functions and parameters

| Call in the notebook workflow | What the parameters do |
| --- | --- |
| `VideoCapture(path)`, `read()`, and `set(CAP_PROP_POS_FRAMES, frame)` | Opens and reads a clip. Frame seeking retrieves selected views for figures and point colors. |
| `resize(frame, size, interpolation=INTER_AREA)` and `cvtColor(frame, code)` | Limits processing height to 960 pixels while preserving aspect ratio. `COLOR_BGR2GRAY` prepares frames for tracking and calibration. `COLOR_BGR2RGB` prepares display frames. |
| `findChessboardCornersSB(gray, (9, 6))` | Finds the inner corners in a sampled calibration frame. |
| `calibrateCamera(grid, views, image_size, None, None, flags=CALIB_USE_LU \| CALIB_FIX_K3)` | Fits intrinsics and distortion from board points and observed corners. Uses LU decomposition and holds the third radial distortion coefficient fixed. |
| `projectPoints(grid, r, t, K, d)` | Predicts checkerboard corner pixels for a fitted board pose to check each view's error. |
| `fillPoly(mask, [vertices], 255)` and `circle(mask, center, 7, 0, -1)` | Fills the object outline and excludes a filled 7-pixel-radius disk around existing tracks before adding corners. |
| `goodFeaturesToTrack(gray, count, 0.006, 7, mask=mask)` | Detects up to the requested number of new corners in the mask. The score cutoff is 0.6% of the best corner score, and new corners are at least 7 pixels apart. |
| `calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)` | Tracks points with a 21 × 21 window through pyramid levels 0–3. `None` supplies no starting estimates for the new locations. I apply the same settings in reverse and reject large forward patch errors (24 or more) or backward errors (0.8 pixels or more). |
| `undistortPoints(pixels, K, d)` | Removes the calibrated distortion and gives normalized coordinates. |
| `setRNGSeed(566)` and `findEssentialMat(points1, points2, I, method=RANSAC, prob=0.999, threshold=2/f)` | Seeds OpenCV's random generator and estimates the essential matrix with 99.9% RANSAC confidence. The threshold of 2 pixels is divided by the mean of the horizontal and vertical focal lengths, $f=(f_x+f_y)/2$, because the input points are normalized. |
| `recoverPose(E, points1, points2, I, mask=inliers)` and `triangulatePoints(P1, P2, points1, points2)` | Selects a relative pose using the essential-matrix inliers, then triangulates points from the two projection matrices and normalized observations. |
| `solvePnPRansac(xyz, uv, I, None, iterationsCount=200, reprojectionError=4/f, confidence=0.999, flags=SOLVEPNP_EPNP)` | Registers a camera from existing 3D points and normalized observations. Uses up to 200 iterations, a four-pixel equivalent threshold, and EPnP. `I` and `None` are the identity camera matrix and no distortion for the normalized input. |
| `solvePnPRefineLM(xyz, uv, I, None, rvec, tvec)` and `Rodrigues(rvec)` | Refines the starting pose on the PnP inliers and converts its rotation vector to a matrix. |
