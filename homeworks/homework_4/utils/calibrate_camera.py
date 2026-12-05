"""Calibrate a camera from multiple views of an ArUco marker or checkerboard."""

from pathlib import Path

import cv2
import numpy as np


def calibrate_checkerboard(image_paths, pattern_size):
    """Return pixel intrinsics from checkerboard photos and their detection count.

    pattern_size is (columns, rows) in inner corners. The grid uses one unit
    per square because its physical scale affects only the board poses.
    """
    grid = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float32)
    grid[:, :2] = np.indices(pattern_size).T.reshape(-1, 2)
    object_points, image_points = [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)

    for filename in image_paths:
        gray = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read calibration image: {filename}")
        if image_size is None:
            image_size = gray.shape[::-1]
        if gray.shape[::-1] != image_size:
            raise ValueError("All calibration photos must have the same resolution.")

        # Detect on a smaller image, then refine at native resolution.
        small = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        found, corners = cv2.findChessboardCornersSB(small, pattern_size)
        if found:
            scale = np.array(image_size, dtype=np.float32) / small.shape[::-1]
            corners = ((corners + 0.5) * scale - 0.5).astype(np.float32)
            cv2.cornerSubPix(gray, corners, (8, 8), (-1, -1), criteria)
            object_points.append(grid)
            image_points.append(corners)

    if len(image_points) < 10:
        raise ValueError(f"Need at least ten usable checkerboard views; found {len(image_points)}.")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None, flags=cv2.CALIB_USE_LU
    )
    return rms, matrix, distortion, image_size, len(image_points)


class CalibrateCamera:
    def __init__(self, image_dir, marker_length_m, marker_id=42,
                 dictionary=cv2.aruco.DICT_6X6_250):
        """Set the measured black-square side (meters), excluding white margin."""
        if marker_length_m is None or not np.isfinite(marker_length_m) or marker_length_m <= 0:
            raise ValueError("Set marker_length_m to the measured black-square side in meters.")
        self.image_dir = Path(image_dir)
        self.marker_length_m = marker_length_m
        self.marker_id = marker_id
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), parameters
        )

    def calibrate_camera(self):
        """Detect corners, fit intrinsics/distortion, and return OpenCV's results.

        Use varied marker tilts and image positions at the motion video's resolution.
        At least ten usable photographs are required; aim for 20–30 varied views.
        Repeated front-facing views alone do not constrain calibration well.
        RMS is a reprojection error in pixels, not a physical distance error.
        """
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Calibration image folder not found: {self.image_dir}")
        files = sorted(p for p in self.image_dir.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
        if not files:
            raise ValueError(f"Add ArUco marker photographs to {self.image_dir} first.")

        half = self.marker_length_m / 2
        object_template = np.array([
            [-half, half, 0], [half, half, 0],
            [half, -half, 0], [-half, -half, 0],
        ], dtype=np.float32)
        object_points, image_points = [], []
        self.image_size = None
        self.used_images = []
        for filename in files:
            gray = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Could not read calibration image: {filename}")
            size = gray.shape[::-1]
            if self.image_size is None:
                self.image_size = size
            if size != self.image_size:
                raise ValueError("All calibration photographs must have the same resolution.")
            corners, ids, _ = self.detector.detectMarkers(gray)
            if ids is not None:
                matches = np.flatnonzero(ids.flatten() == self.marker_id)
                if matches.size == 1:
                    object_points.append(object_template.copy())
                    image_points.append(corners[matches[0]].reshape(4, 1, 2).astype(np.float32))
                    self.used_images.append(filename.name)

        print(f"Marker {self.marker_id} found in {len(image_points)} of {len(files)} images.")
        if len(image_points) < 10:
            raise ValueError("Need at least ten usable marker views with varied tilts and positions.")
        self.rms_error, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            object_points, image_points, self.image_size, None, None,
            flags=cv2.CALIB_USE_LU,
        )
        if not (np.isfinite(self.camera_matrix).all() and np.isfinite(self.dist_coeffs).all()
                and np.isfinite(self.rms_error)):
            del self.camera_matrix
            raise ValueError("Calibration failed; collect more varied marker views.")
        print(f"RMS reprojection error: {self.rms_error:.3f} pixels")
        print("Camera matrix:\n", self.camera_matrix)
        print("Distortion coefficients:\n", self.dist_coeffs)
        return self.rms_error, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs

    def save_calibration(self, filename="camera_calibration.npz"):
        """Save results using the keys expected by CameraMotion.from_calibration."""
        if not hasattr(self, "camera_matrix"):
            raise ValueError("Run calibrate_camera() before saving calibration.")
        np.savez(filename, camera_matrix=self.camera_matrix, dist_coeffs=self.dist_coeffs,
                 image_size=self.image_size, rms_error=self.rms_error)
        print(f"Saved calibration to {Path(filename).resolve()}")
