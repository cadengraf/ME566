"""Track Shi–Tomasi corners on an object using sparse Lucas–Kanade flow."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .video_helpers import VideoHelper


class PointTracker:
    def __init__(self, video_path):
        self.video_path = Path(video_path)

    def track_points(self, roi, output_path="results/coke_tracked.mp4", max_points=40,
                     quality_level=0.02, min_distance=7, fb_threshold=1.0,
                     max_lk_error=30.0, trail_length=20, min_patch_similarity=0.70,
                     replenish_points=True):
        """Select corners in first-frame ROI (x, y, width, height), then track.

        Coordinates are original-video pixels. IDs never change or get reused.
        With replenish_points=True, a Coke-specific silhouette follows the red
        cap and label to locate the whole bottle, including its clear body and
        dark base. Detection is spread over vertical bands. New corners get new
        IDs; lost original tracks are never silently reassigned.
        Failed tracks stay lost; their in-memory coordinates are NaN. Forward/backward
        consistency, patch error, and original-patch similarity reject bad flow,
        but do not guarantee
        a point still belongs to the same physical surface. Inspect the overlay.
        Output uses H.264 for embedded notebook playback, without audio.
        """
        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)
        if self.video_path.resolve() == Path(output_path).resolve():
            raise ValueError("Output must differ from the input video.")
        if max_points < 1 or trail_length < 1 or fb_threshold <= 0 or max_lk_error <= 0:
            raise ValueError("Point count, trail length, and error thresholds must be positive.")
        if not -1 <= min_patch_similarity <= 1:
            raise ValueError("min_patch_similarity must be between -1 and 1.")
        capture = cv2.VideoCapture(str(self.video_path))
        writer = None
        try:
            if not capture.isOpened():
                raise IOError(f"Cannot open video: {self.video_path}")
            ok, first = capture.read()
            if not ok:
                raise ValueError("Video has no readable frames.")
            height, width = first.shape[:2]
            x, y, w, h = roi
            if (any(not isinstance(v, (int, np.integer)) for v in roi)
                    or x < 0 or y < 0 or w <= 0 or h <= 0
                    or x + w > width or y + h > height):
                raise ValueError(f"ROI must fit inside the {width}x{height} first frame.")
            mask = np.zeros((height, width), np.uint8)
            mask[y:y+h, x:x+w] = 255
            previous_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
            object_center = np.array([x+w/2, y+h*0.55])
            if replenish_points:
                mask, object_center = self._bottle_mask(first, object_center)
                # Keep initial selection inside the supplied whole-bottle ROI.
                roi_mask = np.zeros_like(mask)
                roi_mask[y:y+h, x:x+w] = 255
                mask &= roi_mask
            points = self._detect_object_corners(
                mask, previous_gray, np.empty((0, 1, 2), np.float32),
                max_points, quality_level, min_distance,
            )
            if points is None:
                raise ValueError("No corners in ROI. Choose a textured part of the object.")
            self.initial_points = points.copy()
            self.first_frame = first.copy()
            self.roi = tuple(roi)
            count = len(points)
            initial_count = count
            ids = np.arange(count)
            templates = [cv2.getRectSubPix(previous_gray, (15, 15), tuple(p))
                         for p in points[:, 0]]
            histories = {int(i): [tuple(p)] for i, p in zip(ids, points[:, 0])}
            colors = np.random.default_rng(566).integers(60, 256, (count, 3))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Video FPS is unavailable; cannot preserve playback timing.")
            self.output_path = Path(output_path)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(self.output_path), cv2.VideoWriter_fourcc(*"avc1"),
                                     fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("H.264 encoding is unavailable in this OpenCV installation.")
            lk = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            records, summaries = [], []
            frame_index = 0
            frame = first
            while True:
                if frame_index > 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    object_mask = None
                    if replenish_points:
                        object_mask, object_center = self._bottle_mask(frame, object_center)
                    if len(points):
                        forward, status, error = cv2.calcOpticalFlowPyrLK(
                            previous_gray, gray, points, None, **lk)
                        keep = np.zeros(len(points), dtype=bool)
                        if forward is not None and status is not None and error is not None:
                            candidate = (status.ravel() == 1) & np.isfinite(forward).all(axis=(1, 2))
                            candidate &= np.isfinite(error.ravel()) & (error.ravel() < max_lk_error)
                            candidate &= ((forward[:, 0, 0] >= 0) & (forward[:, 0, 0] < width)
                                          & (forward[:, 0, 1] >= 0) & (forward[:, 0, 1] < height))
                            indices = np.flatnonzero(candidate)
                            if len(indices):
                                backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
                                    gray, previous_gray, forward[indices], None, **lk)
                                if backward is not None and back_status is not None:
                                    difference = np.linalg.norm(backward[:, 0] - points[indices, 0], axis=1)
                                    keep[indices] = (back_status.ravel() == 1) & (difference < fb_threshold)
                            # Check against the original appearance, not just the
                            # previous frame, to reduce slow cumulative drift.
                            for j in np.flatnonzero(keep):
                                patch = cv2.getRectSubPix(gray, (15, 15), tuple(forward[j, 0]))
                                similarity = cv2.matchTemplate(
                                    patch, templates[int(ids[j])], cv2.TM_CCOEFF_NORMED
                                )[0, 0]
                                keep[j] = np.isfinite(similarity) and similarity >= min_patch_similarity
                                if keep[j] and object_mask is not None:
                                    px, py = np.rint(forward[j, 0]).astype(int)
                                    keep[j] = (0 <= px < width and 0 <= py < height
                                               and object_mask[py, px] != 0)
                            points = forward[keep]
                        else:
                            points = np.empty((0, 1, 2), np.float32)
                        ids = ids[keep]
                        for point_id, point in zip(ids, points[:, 0]):
                            histories[int(point_id)].append(tuple(point))
                            histories[int(point_id)] = histories[int(point_id)][-trail_length:]
                    previous_gray = gray
                    if replenish_points and len(points) < max_points // 2:
                        new_points = self._detect_object_corners(
                            object_mask, gray, points, max_points-len(points),
                            quality_level, min_distance,
                        )
                        if new_points is not None:
                            new_ids = np.arange(count, count+len(new_points))
                            for point_id, p in zip(new_ids, new_points[:, 0]):
                                templates.append(cv2.getRectSubPix(gray, (15, 15), tuple(p)))
                                histories[int(point_id)] = [tuple(p)]
                            points = np.concatenate([points, new_points])
                            ids = np.concatenate([ids, new_ids])
                            count += len(new_points)
                            colors = np.random.default_rng(566).integers(60, 256, (count, 3))
                current = {int(i): p for i, p in zip(ids, points[:, 0])}
                annotated = frame.copy()
                for point_id in range(count):
                    p = current.get(point_id)
                    records.append(dict(frame=frame_index, time_s=frame_index/fps,
                                        point_id=point_id, tracked=p is not None,
                                        x_px=float(p[0]) if p is not None else np.nan,
                                        y_px=float(p[1]) if p is not None else np.nan))
                    if p is None:
                        continue
                    color = tuple(int(c) for c in colors[point_id])
                    trail = np.rint(histories[point_id]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(annotated, [trail], False, color, 2)
                    center = tuple(np.rint(p).astype(int))
                    cv2.circle(annotated, center, 4, color, -1)
                    cv2.putText(annotated, str(point_id), (center[0]+5, center[1]-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                cv2.putText(annotated, f"Frame {frame_index} | active {len(ids)} | IDs {count}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                writer.write(annotated)
                summaries.append(dict(frame=frame_index, tracked_points=len(ids)))
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
            self.tracks = pd.DataFrame(records)
            self.summary = pd.DataFrame(summaries)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        print(f"Selected {initial_count} initial points; {count} distinct IDs over "
              f"{len(self.summary)} frames; {len(ids)} active in the last frame.")
        print(f"Saved annotated video: {self.output_path}")
        return self.tracks

    @classmethod
    def _bottle_mask(cls, frame, previous_center):
        """Approximate this bottle's silhouette from the label and cap geometry.

        The red landmarks locate the object; features are allowed everywhere
        inside the resulting silhouette. This is a clip-specific shape model,
        not pixel-perfect segmentation or a general bottle detector.
        """
        label, center = cls._object_mask(frame, previous_center)
        if not label.any():
            return label, previous_center
        lx, ly, lw, lh = cv2.boundingRect(label)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 90, 45), (12, 255, 255))
        red |= cv2.inRange(hsv, (168, 90, 45), (179, 255, 255))
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        caps = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if (cv2.contourArea(contour) > 150 and y+h < ly
                    and abs(x+w/2-center[0]) < lw/2 and w >= h*.7):
                caps.append((y+h, (x, y, w, h)))
        if not caps:
            return np.zeros_like(label), previous_center
        _, (cx, cy, cw, ch) = max(caps)
        cap_center = cx+cw/2
        body_center = lx+lw/2
        half_width = lw/2
        shoulder_y = ly-lh*.22
        neck_y = cy+ch+(ly-cy-ch)*.30
        bottom_y = center[1]+.80*(center[1]-cy)
        # In this clip the liquid/base is dark against a light table. Use that
        # evidence to shorten the shape instead of selecting table corners below it.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        left = max(0, int(body_center-lw*.30))
        right = min(gray.shape[1], int(body_center+lw*.30))
        top = min(gray.shape[0], ly+lh)
        bottom = min(gray.shape[0], int(bottom_y)+1)
        if right > left and bottom > top:
            dark_rows = np.flatnonzero((gray[top:bottom, left:right] < 90).mean(axis=1) > .35)
            if len(dark_rows):
                bottom_y = min(bottom_y, top+dark_rows[-1]+5)
        polygon = np.array([
            [cx+2, cy+2], [cx+cw-2, cy+2],
            [cap_center+cw*.43, neck_y],
            [body_center+half_width*.94, shoulder_y],
            [body_center+half_width*.95, bottom_y-lh*.20],
            [body_center+half_width*.65, bottom_y],
            [body_center-half_width*.65, bottom_y],
            [body_center-half_width*.95, bottom_y-lh*.20],
            [body_center-half_width*.94, shoulder_y],
            [cap_center-cw*.43, neck_y],
        ], dtype=np.int32)
        mask = np.zeros_like(label)
        cv2.fillPoly(mask, [polygon], 255)
        return mask, center

    @staticmethod
    def _object_mask(frame, previous_center):
        """Follow the red component nearest the preceding label center."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 90, 45), (12, 255, 255))
        red |= cv2.inRange(hsv, (168, 90, 45), (179, 255, 255))
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray)
        candidates = []
        for contour in contours:
            if cv2.contourArea(contour) < 300:
                continue
            moments = cv2.moments(contour)
            center = np.array([moments['m10']/moments['m00'], moments['m01']/moments['m00']])
            candidates.append((float(np.linalg.norm(center-previous_center)), contour, center))
        if not candidates:
            return mask, previous_center
        distance, contour, center = min(candidates, key=lambda candidate: candidate[0])
        if distance > 60:
            return mask, previous_center
        cv2.drawContours(mask, [cv2.convexHull(contour)], -1, 255, -1)
        return mask, center

    @staticmethod
    def _detect_object_corners(object_mask, gray, points, count, quality, distance):
        """Spread corners over six height bands instead of filling the label."""
        mask = cv2.erode(object_mask, np.ones((5, 5), np.uint8))
        for p in points[:, 0]:
            cv2.circle(mask, tuple(np.rint(p).astype(int)), max(1, round(distance)), 0, -1)
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows) or count < 1:
            return None
        edges = np.linspace(rows[0], rows[-1]+1, 7, dtype=int)
        selected = []
        # Balance the total active points across body regions, including existing ones.
        target = max(1, int(np.ceil((count+len(points))/6)))
        for top, bottom in zip(edges[:-1], edges[1:]):
            existing = np.count_nonzero((points[:, 0, 1] >= top) & (points[:, 0, 1] < bottom))
            quota = min(target-int(existing), count-len(selected))
            if quota <= 0:
                continue
            band = np.zeros_like(mask)
            band[top:bottom] = mask[top:bottom]
            found = cv2.goodFeaturesToTrack(gray, maxCorners=quota, qualityLevel=quality,
                                           minDistance=distance, mask=band, blockSize=7)
            if found is not None:
                selected.extend(found[:, 0])
        return np.float32(selected).reshape(-1, 1, 2) if selected else None

    def show_initial_points(self):
        """Show the selection rectangle and numbered initial corners inline."""
        image = self.first_frame.copy()
        x, y, w, h = self.roi
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        for i, point in enumerate(self.initial_points[:, 0]):
            center = tuple(np.rint(point).astype(int))
            cv2.circle(image, center, 3, (0, 255, 255), -1)
            cv2.putText(image, str(i), center, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
        fig, ax = plt.subplots(figsize=(5, 8))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title("Initial bottle points (original pixel coordinates)")
        ax.axis("off")
        plt.show()
        plt.close(fig)

    def show_video(self, width=406, height=720):
        VideoHelper(self.output_path).show_video(width=width, height=height)
