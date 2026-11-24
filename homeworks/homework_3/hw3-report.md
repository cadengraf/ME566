# Homework 3: Questions 3–5

## 3. Panorama size

The panorama uses `Image.jpeg`, `Image (1).jpeg`, `Image (2).jpeg`, and `Image (3).jpeg`. Matching and stitching use resized copies at 900 × 1200 pixels. `Image (1).jpeg` is the reference image.

`Panorama.py` transforms the four corners of every selected image into reference coordinates. It takes the minimum and maximum coordinates across all images, rounds outward, and adds a small border. The resulting canvas is **2135 pixels wide × 1810 pixels high**. A translation of **867 pixels in x and 135 pixels in y** moves negative reference coordinates onto the canvas. These dimensions apply to the resized images.

## 4. Warp onto a blank canvas

`warp_image(0)` applies `translation @ homography` using `cv2.warpPerspective`, placing the first image onto an otherwise black canvas. `check_containment()` verifies that all transformed corners lie inside the canvas; all four images pass. The script also rejects homographies whose projection horizon crosses an image, since such an image cannot be fully contained in a finite canvas.

## 5. Stitching and remaining issues

![Four-image panorama](results/hw3-panorama.png)

The script warps each image separately and blends overlaps with weights that taper near each source image's edges. It does not use OpenCV's Stitcher. Estimated overlap is checked for all six image pairs in both images' coordinate systems; the largest fraction is **75.6%**, below the assignment's 80% limit. These are homography-based area estimates, not independently measured physical overlap.

The saved panorama shows duplicated edges around the blinds, curtain rail, and TV area. A single homography cannot align every depth when the camera translates between views; feature localization and accumulated transform error can also contribute. The TV's reflections may change with viewpoint. Feather blending smooths transitions but averages misaligned edges, leaving ghosting.

To improve alignment, capture images while rotating about the optical center, use well-distributed reliable matches, and jointly refine the image transforms. Lens calibration can reduce distortion. Exposure locking or compensation can reduce visible brightness changes. Seam selection and multiband blending can reduce visible transitions, although they do not correct the underlying geometry. Black regions around the panorama are uncovered canvas; cropping can remove them at the cost of losing scene content.

OpenCV reference: [perspective warping](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).
