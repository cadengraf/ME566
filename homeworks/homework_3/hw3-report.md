# Homework 3: Panorama stitching

## Capture and setup

I took ten overlapping portrait photos while turning from the window and sofa toward the doors. `Image.jpeg` is photo 0, followed by the files numbered 1–9. For a similar capture, stand in one spot, turn the camera a little between shots, and keep distinctive features visible in neighboring views. I used photos 0–3 for the panorama. Stitching all ten in a single flat reference frame made one image cross the projection horizon, which left its projected bounds unbounded.

From the repository root, run `python -m pip install -r requirements.txt` (see [requirements.txt](../../requirements.txt)). Put the original JPEGs in `homeworks/homework_3/hw3-images/` and run [hw3.ipynb](hw3.ipynb) from `homeworks/homework_3`. Include the source photos and panorama when sharing the assignment. Git ignores both image formats. The supplied code is in [image_helpers.py](utils/image_helpers.py), [FeatureMatching.py](utils/FeatureMatching.py), and [Panorama.py](utils/Panorama.py). The reported results were produced with OpenCV 5.0.0.

## Match features and check the homographies

I resized each photo to 900 × 1200 pixels, detected Shi–Tomasi corners, and computed SIFT descriptors at those corners. For each descriptor, I kept the nearest match when its distance was less than 75% of the second nearest distance. OpenCV's `findHomography` used RANSAC with a 3-pixel reprojection threshold at the resized resolution.

| Adjacent pair | Ratio-test matches | RANSAC inliers | Median error (px) |
| --- | ---: | ---: | ---: |
| 0 → 1 | 324 | 149 | 1.42 |
| 1 → 2 | 261 | 127 | 1.39 |
| 2 → 3 | 225 | 95 | 1.58 |
| 3 → 4 | 363 | 205 | 1.26 |
| 4 → 5 | 306 | 152 | 1.40 |
| 5 → 6 | 79 | 21 | 1.42 |
| 6 → 7 | 26 | 11 | 1.40 |
| 7 → 8 | 70 | 43 | 1.27 |
| 8 → 9 | 157 | 65 | 1.44 |

I chained the neighboring homographies to the middle reference photo. If $H_{i\to j}$ maps photo $i$ into photo $j$ and $G_j$ maps photo $j$ into the reference, then $G_i=G_jH_{i\to j}$. For steps in the opposite direction, I used the inverse of the neighboring transform. The reference is photo 4 for the full sequence and photo 1 for the panorama. The notebook also reports the transforms in original pixel coordinates.

To check the chains, I matched nonadjacent photos directly to the reference. I used the direct fit to screen the matches, then measured how far the chained projections landed from those matches.

| Run | Source → reference | Direct inliers | Direct fit median (px) | Chain median (px) | Chain 90th percentile (px) |
| --- | --- | ---: | ---: | ---: | ---: |
| All ten images | 2 → 4 | 13 | 1.36 | 19.55 | 29.85 |
| All ten images | 6 → 4 | 7 | 0.24 | 7.08 | 40.55 |
| Four-image panorama | 3 → 1 | 10 | 0.96 | 1.85 | 3.88 |

For example, the 3 → 1 chain maps the feature at $(630,641)$ to $(221.47,650.65)$. Its directly matched point is $(222,651)$, **0.63 pixels** away. The four-photo chain had a median error of **1.85 pixels**. The checks on the full sequence had larger errors, and the 6 → 4 check had only seven inliers.

## Size the canvas and warp a photo

I projected the four corners of each selected photo into the reference frame, rounded the bounds outward, and added two pixels of padding on each side. This gave a **2135 × 1810 pixel** canvas. A translation of **(867, 135) pixels** shifted the projected coordinates onto the canvas. If $T$ is that translation, the warp for photo $i$ is $C_i=TG_i$.

I used `warpPerspective` to warp photo 0 onto a blank canvas. The notebook shows that warp and checks that the projected corners of all four photos fit.

| Image | Canvas x range (px) | Canvas y range (px) | Fully contained |
| --- | ---: | ---: | --- |
| 0 | 1067.32–2131.97 | 95.46–1440.26 | Yes |
| 1 | 867.00–1767.00 | 135.00–1335.00 | Yes |
| 2 | 581.56–1588.40 | 108.48–1491.43 | Yes |
| 3 | 2.04–1387.07 | 2.02–1806.51 | Yes |

## Stitch and assess the result

For each pair I projected one photo's outline into the other and divided the intersection area by the area of the receiving photo. I checked both directions because the percentages can differ.

| Pair | First image covered | Second image covered |
| --- | ---: | ---: |
| 0, 1 | 71.16% | 73.29% |
| 0, 2 | 50.76% | 52.61% |
| 0, 3 | 27.61% | 27.90% |
| 1, 2 | 75.58% | 75.21% |
| 1, 3 | 50.77% | 48.75% |
| 2, 3 | 71.07% | 68.57% |

The largest overlap was **75.58%**, below the **80%** limit. I warped and blended the photos in [Panorama.py](utils/Panorama.py). Each photo fades toward its edges over 80 pixels. At each output pixel, the blend divides the sum of warped weighted colors by the sum of warped weights.

![Four-image panorama](results/hw3-panorama.png)

The blinds, curtain rail, and TV have visible double edges. Camera translation can shift nearby and distant objects by different amounts, and chaining the homographies adds alignment error. Feathering makes those offsets visible where the warped photos overlap. Rotating about the camera's optical center would reduce parallax. Better aligned seams or joint refinement of the homographies could reduce the doubling. The black margins are outside the warped photos.


## Equations used in the pipeline

### Find and match features

Shi–Tomasi scores a pixel by $\lambda_{\min}(M)$, where $M$ sums the outer products of image gradients $\nabla I(q)$ over its neighborhood $B$:

$$
M=\sum_{q\in B}\nabla I(q)\nabla I(q)^\top .
$$

A high minimum eigenvalue means the intensity varies in two directions. SIFT describes the patch at that corner using gradient orientations. For a source descriptor, the matcher uses Euclidean distance $d(a,b)=\|a-b\|_2$ and retains the closest candidate if $d_1<0.75d_2$.

A gradient measures how quickly brightness changes between nearby pixels. A black-to-white boundary can give a strong gradient across the edge. Moving along a straight edge barely changes what you see. Near a corner, such as the corner of a dark TV against a light wall, moving in two different directions can change what you see. Shi–Tomasi picks those spots. SIFT describes the area around each spot so I can match it in the next photo. I keep a match when the best candidate is clearly closer than the runner-up.

### Fit and check a homography

Write a source point as $\tilde p_i=(x_i,y_i,1)^\top$ and define $\pi(a,b,c)=(a/c,b/c)$. The predicted destination and reprojection error are

$$
\hat p_j=\pi(H_{i\to j}\tilde p_i),\qquad e=\|p_j-\hat p_j\|_2,
$$

where $p_j$ is the observed match. Each match supplies two independent constraints from $\tilde p_j\times(H_{i\to j}\tilde p_i)=0$. RANSAC uses four correspondences in general position for a candidate, counts points within the 3-pixel threshold, and OpenCV refines the fit using the inliers. The chain check uses the same error formula with the chained transform in place of the directly fitted one.

**In plain language.** A homography tells me where a point in one photo should land in the next. Some feature matches are wrong, so RANSAC tries groups of four matches and checks how many matches line up within three pixels. I check the chained transforms against matches from photo pairs that were skipped when building the chain.

### Chain transforms and account for resize

For $n$ photos, the reference index is $r=\lfloor(n-1)/2\rfloor$. The image-to-reference transforms are

$$
G_r=I,\qquad
G_i=G_{i+1}H_{i\to i+1}\quad(i<r),\qquad
G_i=G_{i-1}H_{i-1\to i}^{-1}\quad(i>r).
$$

Matrix products apply the rightmost transform first. The notebook also prints the inverse direction. To express $G_i$ in the original pixel coordinates, use $S_r^{-1}G_iS_i$ with

$$
S_i=\begin{bmatrix}
s_x&0&(s_x-1)/2\\
0&s_y&(s_y-1)/2\\
0&0&1
\end{bmatrix},
\qquad s_x=W'_i/W_i,\quad s_y=H'_i/H_i.
$$

$S_i$ maps original pixel centers to the resized grid. A homography is defined up to a nonzero scale. The code divides by its bottom-right entry, or by its Frobenius norm if that entry is near zero.

Each transform tells me how to get from one photo to the next. To place photo 3 in photo 1’s coordinates, I first map it to photo 2, then map that result to photo 1. The resize factors let me express the locations in the original full-size photos.

### Size the canvas and warp a photo

For sizing, use footprint corners $(0,0),(W',0),(W',H'),(0,H')$. Project them with $G_i$ and check that the homogeneous denominator has the same nonzero sign at all four corners. A zero or sign change means the footprint touches or crosses a line that projects to infinity.

Given the extrema of all projected corners, the padded bounds and canvas transform are

$$
\begin{aligned}
L&=\lfloor x_{\min}\rfloor-2,& R&=\lceil x_{\max}\rceil+2,\\
U&=\lfloor y_{\min}\rfloor-2,& D&=\lceil y_{\max}\rceil+2,\\
W_c&=R-L+1,& H_c&=D-U+1,\\
T&=\begin{bmatrix}1&0&-L\\0&1&-U\\0&0&1\end{bmatrix},&
C_i&=TG_i.
\end{aligned}
$$

The containment check verifies $0\le x<W_c$ and $0\le y<H_c$ for every corner projected with $C_i$.

I map the corners of the photos before drawing anything. The farthest corner on each side tells me how big the blank canvas needs to be. I shift the whole set so it fits inside the canvas, warp the first photo onto it, and check that all four corners are inside.

### Measure overlap

Let $Q_i$ be the footprint of photo $i$. Its fraction covered by photo $j$ is

$$
o_{i\leftarrow j}
=\frac{\operatorname{area}(Q_i\cap (G_i^{-1}G_j)Q_j)}
{\operatorname{area}(Q_i)}.
$$

The same calculation with $i$ and $j$ swapped gives the other fraction. The larger fraction must be at most 0.80 for each pair.

I lay one photo’s outline over the other and measure the area they share. If that area covers 60% of the first photo and 70% of the second, I use 70% for the assignment’s limit. I check every pair this way.

### Blend the photos

For a pixel $(x,y)$ in a resized photo, its blend weight is

$$
w_i(x,y)=\min\left(1,\frac{\min(x+1,W'-x,y+1,H'-y)}{80}\right).
$$

Let $\mathcal W_i$ be the warp using $C_i$, and let $I_i$ be photo $i$. At a covered canvas pixel $q$, the output color is

$$
I_{\mathrm{out}}(q)=
\frac{\sum_i\mathcal W_i(w_iI_i)(q)}
{\sum_i\mathcal W_i(w_i)(q)}.
$$

Pixels with zero total weight stay black. The code rounds and clips the result to the 8-bit range $[0,255]$.

Where photos cover the same spot, I average their colors. A pixel near one photo’s edge has less influence than a pixel farther inside another photo. This softens the transition, but if the photos disagree about where an edge is, the average can still show both edges.

## OpenCV functions and parameters

| Call in the code | What the parameters do |
| --- | --- |
| `cv2.imread(str(path))` | Reads the photo from disk in the default BGR color mode. |
| `cv2.resize(image, size, interpolation=cv2.INTER_AREA)` | Sets the target width and height. Area interpolation is used for downsampling. |
| `cv2.cvtColor(image, code)` | `COLOR_BGR2GRAY` prepares a grayscale image for feature extraction. `COLOR_BGR2RGB` changes the channel order for plotting. |
| `cv2.goodFeaturesToTrack(gray, maxCorners=3000, qualityLevel=0.005, minDistance=6)` | Detects up to 3,000 Shi–Tomasi corners. The score cutoff is 0.5% of the best score, and selected corners must be at least 6 working pixels apart. |
| `cv2.KeyPoint(x, y, 16)` | Sets a keypoint at a detected corner, with a 16-pixel size. |
| `cv2.SIFT_create()` and `sift.compute(gray, keypoints)` | Creates SIFT with default settings and computes descriptors at the supplied keypoints on the grayscale image. |
| `cv2.BFMatcher(cv2.NORM_L2)` and `knnMatch(source_descriptors, destination_descriptors, k=2)` | Uses Euclidean distance to get the two nearest destination descriptors per source descriptor. The code applies the 0.75 ratio test afterward. |
| `cv2.setRNGSeed(566)` | Sets OpenCV's random seed before matching the sequence. |
| `cv2.findHomography(source_points, destination_points, cv2.RANSAC, 3.0)` | Fits the source-to-destination transform robustly with a 3 working-pixel error threshold. Remaining settings use OpenCV defaults. The call returns the transform and inlier mask. |
| `cv2.perspectiveTransform(points, H)` | Maps feature coordinates or footprint corners using the supplied homography. |
| `cv2.drawMatches(src, src_keys, dst, dst_keys, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)` | Draws selected matches between the two images. `None` lets OpenCV allocate the output, and the flag hides unmatched keypoints. The notebook draws up to 40 inlier matches per pair. |
| `cv2.intersectConvexConvex(a, b)` and `cv2.contourArea(a)` | Computes the intersection area of two convex outlines in a common frame and the footprint area used to normalize it. |
| `cv2.warpPerspective(image, C, (W_c, H_c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)` | Uses the source-to-canvas transform and canvas dimensions. Bilinear sampling and a zero border are also the defaults used when warping weighted colors and weights. |
| `cv2.imwrite(str(path), panorama)` | Saves the final image. The output path's `.png` extension selects PNG encoding. |
