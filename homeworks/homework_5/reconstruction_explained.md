The reconstruction uses the 2D point IDs from section 2 to build sparse 3D maps. It does not infer a solid bottle mesh. The bottle must remain rigid and stationary while the camera moves, and matching IDs must follow the same physical feature. Reflections and background details seen through transparent plastic can violate that assumption.

The implementation is [utils/reconstruction.py](utils/reconstruction.py). Import it with `from utils.reconstruction import Reconstruction3D`.

**Camera information and the iPhone assumption**

The recording was made on an iPhone 18 Pro's rear 1× camera. [Apple lists its main camera as 24 mm equivalent](https://www.apple.com/iphone-18-pro/specs/). That is useful for an initial model; it is not an OpenCV calibration. Digital cropping, stabilization, focus, orientation and resizing can change the effective intrinsics.

The notebook explicitly uses an approximation:

```python
reconstruction = Reconstruction3D.from_video(
    "data/coke.mp4", calibration_path=None, focal_length_35mm=24.0
)
```

For a delivered image of width W and height H, the assumption is

\[
f_x=f_y=f=\frac{24}{\sqrt{36^2+24^2}}\sqrt{W^2+H^2},\qquad
c_x=W/2,\quad c_y=H/2.
\]

This equates the delivered video's diagonal field of view with a 24 mm lens on a 36×24 mm reference sensor. It is an approximation to that relationship, not a measurement of this video's field of view. For 406×720 pixels, it gives approximately

\[
K=\begin{bmatrix}458.5&0&203\\0&458.5&360\\0&0&1\end{bmatrix}.
\]

Residual distortion is assumed zero. This does not mean real distortion was measured to be zero. A matching calibration file can replace both assumptions without changing the reconstruction methods.

**1. `__init__`: store the camera model**

**High-school explanation:** The program needs to know how the camera turns directions into pixel locations. This method stores that description and checks that it is usable.

**Master's explanation:** K contains focal lengths in pixel units and the principal point. Together with the distortion vector, it parameterizes the observation model. The extrinsic convention is world-to-camera, Xc=RXw+t. All subsequent methods use that convention consistently. Calibration errors create systematic errors in rays, essential-matrix estimates and triangulated geometry.

**2. `from_video`: load calibration or construct a declared approximation**

**High-school explanation:** Read the image size and either load measured camera settings or estimate them from the assumed lens. The notebook prints when it is estimating.

**Master's explanation:** The method supports calibration NPZ files with `camera_matrix` and `dist_coeffs`; recorded resolution metadata is checked when present. The fallback builds a square-pixel pinhole model using the equivalent-focal-length approximation above. The returned camera model remains fixed during reconstruction; the method does not self-calibrate intrinsics from the motion.

**3. `prepare_tracks`: organize observations by physical point identity**

**High-school explanation:** Put all observations of point 25 together, all observations of point 26 together, and so on. A newly introduced ID is a new point, even if it appears near an old one.

**Master's explanation:** The input is an observation graph: camera frames and landmark IDs are connected by 2D measurements. Duplicate `(frame, point_id)` observations are rejected, missing tracks are omitted, and valid observations are indexed in both directions. This graph determines which cameras can share a reconstruction and where separate components may be necessary.

**4. `undistort_points`: convert pixels into camera directions**

**High-school explanation:** A pixel location depends on the camera's zoom and lens. This method removes those effects, as described by the supplied model, so the point becomes a direction from the camera.

**Master's explanation:** `cv2.undistortPoints` inverts the lens model and produces normalized coordinates x=Xc/Zc and y=Yc/Zc. Without distortion, the relationship is

\[
\tilde{x}\propto K^{-1}[u,v,1]^T.
\]

Normalized observations must be paired with projection matrices `[R|t]`. Multiplying those matrices by K would apply intrinsics twice. The code evaluates errors afterward in ideal-image pixel units using fx and fy.

**5. `get_correspondences`: find the same points in two frames**

**High-school explanation:** Match ID 25 in the first image with ID 25 in the second image. Never pair points just because they occupy the same row in a table.

**Master's explanation:** An intersection of landmark IDs yields ordered 2D–2D correspondences. Each row represents two rays hypothesized to observe one stationary 3D location. Track identity is inherited from optical flow; geometric verification can reject inconsistent tracks but cannot prove that every retained measurement is a physical surface point.

**6. `_rotation_only`: reject a pair with no observable depth**

**High-school explanation:** Turning a camera while standing in the same place changes the image, but gives no second viewpoint for measuring depth. This check avoids inventing depth from that situation.

**Master's explanation:** The method fits proper rotations between normalized bearing vectors with SVD-based orthogonal alignment, including random minimal subsets for robustness. If a rotation alone explains nearly all measurements to a tight subpixel tolerance, the pair is rejected. This is a degeneracy check, not a proof that every accepted pair has accurately estimated translation.

**7. `estimate_relative_pose`: estimate the movement between two cameras**

**High-school explanation:** Use matching points to work out how the second camera turned and which direction it moved relative to the first camera.

**Master's explanation:** `cv2.findEssentialMat` estimates the essential matrix using RANSAC. In normalized coordinates,

\[
x_2^T E x_1=0,\qquad E=[t]_\times R.
\]

RANSAC rejects observations inconsistent with the dominant epipolar geometry. `cv2.recoverPose` resolves the rotation/translation decomposition using positive-depth checks. Translation has unit norm: its direction is available, but the physical baseline length is unknown. Normalized RANSAC thresholds are obtained by approximately converting pixel tolerances with the mean focal length.

**8. `triangulate_points`: estimate a 3D point from two rays**

**High-school explanation:** Each camera sees a point along a particular direction. Find the 3D position that best agrees with both directions.

**Master's explanation:** `cv2.triangulatePoints` solves the homogeneous DLT equations. With Pi=[Ri|ti] and homogeneous landmark X,

\[
\lambda_i[x_i,y_i,1]^T=P_i\tilde X.
\]

Each observation contributes two independent linear equations:

\[
(x_iP_{i,3}-P_{i,1})\tilde X=0,\qquad
(y_iP_{i,3}-P_{i,2})\tilde X=0.
\]

The homogeneous solution is dehomogenized by dividing its first three coordinates by its fourth. Nonfinite solutions and near-zero homogeneous scale are marked missing rather than interpreted as finite points. DLT minimizes an algebraic objective, not the exact nonlinear image error.

**9. `reprojection_errors`: ask whether a point explains an observation**

**High-school explanation:** Put the reconstructed point back into a camera image. Check how close it lands to the location that was actually measured.

**Master's explanation:** For Xc=RX+t, divide by camera depth and compare the predicted normalized coordinate with its observation. The normalized residual is mapped through the upper-left 2×2 block of K to obtain ideal-image pixel error. Camera depth is also returned for cheirality checks. This pipeline uses undistorted observations, so distortion is not applied a second time.

**10. `_ray_angle`: measure whether the two views reveal depth**

**High-school explanation:** Two almost identical viewing directions give an uncertain intersection. Two sufficiently different directions constrain depth better.

**Master's explanation:** Normalized camera rays are rotated into world coordinates with R transpose. Their angle is computed from the dot product of unit directions. A minimum angle of one degree is required by default. This guards against weak triangulation geometry; image displacement alone is insufficient because rotation also moves pixels.

**11. `reconstruct_two_frames`: run section 3**

**High-school explanation:** Take frames 30 and 60, match IDs, estimate the camera relationship, triangulate points, and keep those that pass the checks.

**Master's explanation:** The first camera fixes the coordinate gauge with P0=[I|0]. The second is P1=[R|t], with unit translation norm. Accepted landmarks satisfy essential-matrix inlier, finite-coordinate, positive-depth, pixel-reprojection and ray-angle tests. These tests improve consistency but do not provide metric accuracy. The result is a sparse point table and two camera poses in one arbitrary-scale coordinate system.

The selected frames are one second apart at 30 FPS. They share substantial visible surface while exhibiting a viewpoint change. The notebook shows both source frames and their accepted point locations so this choice can be inspected.

**12. `estimate_camera_pose`: place another video frame into the existing map**

**High-school explanation:** Some points already have 3D positions. Find where the new camera must be so those points appear at their observed image locations.

**Master's explanation:** Existing landmark IDs supply 3D–2D correspondences. `cv2.solvePnPRansac` with EPNP estimates a world-to-camera pose robustly; at least six inliers and a sufficient inlier fraction are required. `cv2.solvePnPRefineLM` refines the pose using the inliers. Positive depth and reprojection checks reject unreliable estimates. Because the 3D landmarks already share a scale, this pose inherits that scale. Independent unit translations from successive essential matrices must not simply be concatenated.

**13. `triangulate_multiview`: refine points using more than two views**

**High-school explanation:** Instead of estimating a point from only two sightings, combine several sightings. Extra views help average out inconsistent measurements.

**Master's explanation:** The DLT rows above are stacked for all selected registered observations, up to 20 temporally distributed views per point. SVD selects the right singular vector associated with the smallest singular value. Depth and reprojection gates remove bad observations, and the fit is repeated. The camera poses are held fixed. This is multi-view point refinement, not joint bundle adjustment over camera and point parameters.

More observations can improve a point estimate when poses and correspondences are accurate. More bad observations or biased camera estimates can also degrade it. Improvement must be measured rather than assumed.

**14. `_grow_component`: extend one consistent map**

**High-school explanation:** Start with two cameras and some 3D points. Add another camera, use it to find more 3D points, and repeat.

**Master's explanation:** Candidate frames are visited outward from the seed. PnP registers frames with enough existing landmarks. Their observations enable triangulation of new landmark IDs. Rejected frames are retried after the map acquires more points. A final multi-view fit updates landmark positions. The seed gauge is retained, so these coordinates remain directly comparable to the two-view initialization.

**15. `_seed_without_print`: initialize additional disconnected groups**

**High-school explanation:** If another part of the video cannot connect to the first group, try starting a new reconstruction from two frames in that part.

**Master's explanation:** This internal helper applies the same essential-pose, cheirality, angle and reprojection gates to candidate seed pairs without rebuilding the observation table. Each successful seed introduces its own gauge and unit baseline. Separate seeds do not share scale merely because the subject is the same bottle.

**16. `reconstruct_video`: run section 4 across the full sequence**

**High-school explanation:** Try to use all video frames. Some join an existing reconstruction; others start a separate group when reliable connections have disappeared. Frames that cannot be reconstructed are listed as failures.

**Master's explanation:** Incremental registration is applied to each observable connected group, and additional seed searches handle remaining frames. Every input frame is accounted for in the in-memory coverage table. Disconnected components have independent rotations, translations and scales. The implementation does not merge them without cross-component constraints, and does not infer camera poses for failed views. Processing the whole sequence is different from successfully reconstructing every frame in one map.

**17. `compare_reconstructions`: compare like with like**

**High-school explanation:** Compare the original points with the same points after extra views have been used. Do not compare unrelated IDs or unrelated map coordinate systems.

**Master's explanation:** Component 0 is initialized with the exact same seed poses as the two-view result, fixing their relative gauge. Common landmark IDs are compared by Euclidean coordinate change in arbitrary units. Both estimates are also reprojected into the same registered observations to compare mean pixel residuals. These are in-sample consistency measurements, not held-out accuracy or ground truth. Other components require a justified similarity alignment before coordinates can be compared.

**18. `show_frame_pair`: show evidence for frame selection**

**High-school explanation:** Show both original images with the accepted point positions marked, so you can see what was reconstructed.

**Master's explanation:** The source frames are extracted at the selected zero-based indices. Only accepted landmark IDs are overlaid at their measured pixel positions. This is a qualitative correspondence diagnostic; it does not replace geometric tests.

**19. `show_reconstruction`: display the actual colored cloud**

**High-school explanation:** Show the reconstructed dots rotating against a plain white background. Their colors come from the video. The dots are not filled in to invent a solid bottle.

**Master's explanation:** An orthographic turntable renderer rotates the reconstructed 3D coordinates, projects them onto a blank canvas, and depth-sorts colored point splats. The animation is embedded directly in notebook output; no image or table export files are written. Separate components remain separate, and the notebook selects the largest connected component for video reconstruction.

**20. `compare_reconstructions`: visualize changes after extra views**

**High-school explanation:** Show the same points before and after multi-view refinement, with matching plot scales and a graph of their image errors.

**Master's explanation:** Both clouds use identical IDs and coordinate limits, avoiding misleading changes caused by auto-scaling. The in-memory comparison stores per-point mean reprojection errors on the same observations. A lower fitting error supports consistency with those observations; it does not prove improved physical shape or metric scale.

**What remains uncertain in the real video**

There is no metric reference to resolve scale and no measured calibration for this recording. Point tracks on highlights, bottle outlines, or refracted background texture may not represent fixed physical surface points. Camera stabilization and rolling shutter can also depart from the assumed fixed-intrinsic pinhole model. Track loss limits connectivity, and the current implementation has neither global bundle adjustment nor loop closure. The results retain these limits instead of presenting the result as an accurate full bottle scan.

[OpenCV's camera geometry documentation](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) describes the projection, pose and triangulation functions used here.
