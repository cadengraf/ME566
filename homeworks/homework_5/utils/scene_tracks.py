"""Track object and surrounding scene features through a handheld video."""

import cv2
import numpy as np
import pandas as pd

from .video_calibration import processing_frame
from .video_helpers import VideoHelper


def _advance(previous, gray, points):
    options = dict(winSize=(21, 21), maxLevel=3)
    forward, status, error = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **options)
    if forward is None:
        return points[:0], np.empty(0, dtype=int)
    xy = forward.reshape(-1, 2)
    width, height = gray.shape[::-1]
    inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
    candidates = np.flatnonzero(status.ravel().astype(bool) & (error.ravel() < 24) & inside)
    if not len(candidates):
        return points[:0], candidates
    backward, status, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward[candidates], None,
                                                  **options)
    if backward is None:
        return points[:0], candidates[:0]
    error = np.linalg.norm((backward - points[candidates]).reshape(-1, 2), axis=1)
    keep = candidates[status.ravel().astype(bool) & (error < 0.8)]
    return forward[keep], keep


def _corners(gray, points, mask, count):
    mask = mask.copy()
    for x, y in np.rint(points.reshape(-1, 2)).astype(int):
        cv2.circle(mask, (x, y), 7, 0, -1)
    found = cv2.goodFeaturesToTrack(gray, count, 0.006, 7, mask=mask)
    return found if found is not None else points[:0]


def _mask(shape, polygon):
    height, width = shape
    vertices = np.rint(np.asarray(polygon) * [(width - 1) / 100, (height - 1) / 100])
    return cv2.fillPoly(np.zeros(shape, np.uint8), [vertices.astype(np.int32)], 255)


def track_scene(path, image_size, foreground, stride=6, max_points=500):
    """Track every frame and retain observations for spaced pose keyframes.

    Foreground polygons mark examples of the object's outline. Background
    observations help estimate camera poses in the same coordinate system.
    """
    video = VideoHelper(path)
    video.load_video()
    ids = np.empty(0, dtype=int)
    points = np.empty((0, 1, 2), dtype=np.float32)
    next_id = 0
    observations, votes = [], []
    try:
        for index, image in enumerate(video.iter_frames()):
            gray = cv2.cvtColor(processing_frame(image), cv2.COLOR_BGR2GRAY)
            if gray.shape[::-1] != image_size:
                raise ValueError(f"{path}: video dimensions differ from calibration {image_size}.")
            if index and len(points):
                points, keep = _advance(previous, gray, points)
                ids = ids[keep]
            previous = gray

            if index in foreground:
                target = _mask(gray.shape, foreground[index])
                extra = _corners(gray, points, target, 70)
                points = np.concatenate((points, extra))
                ids = np.r_[ids, np.arange(next_id, next_id + len(extra))]
                next_id += len(extra)
                x, y = points.reshape(-1, 2).astype(int).T
                votes.extend(zip(ids, target[y, x] > 0))
            if index % stride == 0 and len(points) < max_points:
                extra = _corners(gray, points, np.full(gray.shape, 255, np.uint8),
                                 max_points - len(points))
                points = np.concatenate((points, extra))
                ids = np.r_[ids, np.arange(next_id, next_id + len(extra))]
                next_id += len(extra)
            if index % stride == 0 or index in foreground:
                rows = np.column_stack((np.full(len(ids), index), ids, points.reshape(-1, 2)))
                observations.append(rows)
    finally:
        video.close_video()

    if not observations or not any(len(rows) for rows in observations):
        raise ValueError(f"No usable feature tracks in {path}.")
    tracks = pd.DataFrame(np.concatenate(observations), columns=["frame", "point_id", "x_px", "y_px"])
    tracks = tracks.astype({"frame": int, "point_id": int})
    tracks["tracked"] = True
    labels = pd.DataFrame(votes, columns=["point_id", "foreground"]).groupby("point_id").foreground
    foreground_ids = labels.mean().loc[lambda p: p >= 0.75].index
    return tracks, foreground_ids, index + 1
