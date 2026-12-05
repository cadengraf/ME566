"""Estimate intrinsics from the checkerboard video paired with each scan."""

import cv2
import numpy as np

from .video_helpers import VideoHelper


def processing_frame(frame, max_height=960):
    """Use the same resize for calibration and object footage."""
    height, width = frame.shape[:2]
    if height <= max_height:
        return frame
    return cv2.resize(frame, (round(width * max_height / height), max_height),
                      interpolation=cv2.INTER_AREA)


def calibrate_video(path, pattern=(9, 6), stride=15):
    """Fit intrinsics in processing pixels using sampled checkerboard views."""
    video = VideoHelper(path)
    video.load_video()
    grid = np.zeros((pattern[0] * pattern[1], 3), dtype=np.float32)
    grid[:, :2] = np.indices(pattern).T.reshape(-1, 2)
    observations = []
    try:
        for index, frame in enumerate(video.iter_frames()):
            if index % stride:
                continue
            gray = cv2.cvtColor(processing_frame(frame), cv2.COLOR_BGR2GRAY)
            image_size = gray.shape[::-1]
            found, corners = cv2.findChessboardCornersSB(gray, pattern)
            if found:
                observations.append(corners)
    finally:
        video.close_video()
    detected = len(observations)
    if detected < 10:
        raise ValueError(f"{path}: need ten checkerboard detections, found {detected}.")

    def fit(views):
        return cv2.calibrateCamera([grid] * len(views), views, image_size, None, None,
                                   flags=cv2.CALIB_USE_LU | cv2.CALIB_FIX_K3)

    rms, matrix, distortion, rotations, translations = fit(observations)
    per_view = np.array([
        np.sqrt(np.mean(np.sum((cv2.projectPoints(grid, r, t, matrix, distortion)[0]
                                - corners) ** 2, axis=2)))
        for corners, r, t in zip(observations, rotations, translations)
    ])
    cutoff = max(0.6, 2.5 * np.median(per_view))
    retained = [corners for corners, error in zip(observations, per_view) if error <= cutoff]
    if 10 <= len(retained) < detected:
        rms, matrix, distortion, _, _ = fit(retained)
        observations = retained
    return dict(camera_matrix=matrix, dist_coeffs=distortion, image_size=image_size,
                rms_px=rms, detected=detected, used=len(observations), path=path)
