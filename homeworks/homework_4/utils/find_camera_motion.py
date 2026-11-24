import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path

class CameraMotion:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs

    def estimate_motion(self, object_points, image_points):
        """
        Estimate the object-to-camera pose from 3D points and their image pixels.

        Parameters:
        - object_points: A numpy array of shape (N, 3) containing the 3D coordinates of the object points.
        - image_points: A numpy array of shape (N, 2) containing the 2D coordinates of the image points.

        Returns:
        - rvec, tvec: Transform object coordinates into camera coordinates:
          X_camera = R @ X_object + tvec. Translation uses object_points' units.
        """
        # Ensure that object_points and image_points are in the correct shape
        object_points = np.asarray(object_points, dtype=np.float32).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)

        # Use solvePnP to estimate the pose
        success, rvec, tvec = cv2.solvePnP(object_points, image_points, self.camera_matrix, self.dist_coeffs)

        if not success:
            raise ValueError("Could not estimate camera motion.")

        return rvec, tvec

    def estimate_marker_pose(self, corners, marker_length):
        """Estimate a square marker's pose from its four detected corners.

        marker_length is the measured outer black square's side, excluding the
        white margin. Use meters for translations in meters. Corners must use
        ArUco's order: top-left, top-right, bottom-right, bottom-left.
        The marker frame is centered, with x right, y up, and z out of its face.
        """
        if not np.isfinite(marker_length) or marker_length <= 0:
            raise ValueError("marker_length must be positive and finite.")
        image_points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        if image_points.shape != (4, 2):
            raise ValueError("Expected exactly four marker corners.")
        half = marker_length / 2
        object_points = np.array([
            [-half, half, 0],
            [half, half, 0],
            [half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float64)
        success, rvec, tvec = cv2.solvePnP(
            object_points, image_points, self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise ValueError("Could not estimate marker pose.")
        return rvec, tvec

    @staticmethod
    def relative_camera_motion(initial_pose, current_pose):
        """Return the current camera pose expressed in initial-camera axes.

        Both poses are (rvec, tvec) for the SAME stationary marker. The returned
        4x4 matrix maps current-camera coordinates to initial-camera coordinates.
        Its translation is camera displacement from the initial position; its
        rotation columns are the current camera axes in initial-camera axes.
        """
        rvec0, tvec0 = initial_pose
        rvec, tvec = current_pose
        rotation0, _ = cv2.Rodrigues(np.asarray(rvec0, dtype=np.float64))
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        relative = np.eye(4)
        relative[:3, :3] = rotation0 @ rotation.T
        relative[:3, 3] = (
            np.asarray(tvec0).reshape(3)
            - relative[:3, :3] @ np.asarray(tvec).reshape(3)
        )
        return relative

    @classmethod
    def from_calibration(cls, filename):
        """Load an npz file containing camera_matrix and dist_coeffs."""
        with np.load(filename) as calibration:
            return cls(calibration["camera_matrix"], calibration["dist_coeffs"])

    def track_motion(self, source, marker_length_m, marker_id=42,
                     show_preview=True, max_frames=1800,
                     dictionary=cv2.aruco.DICT_6X6_250):
        """Track a stationary marker in a video path or webcam index.

        The first valid detection defines the initial camera frame. Positions
        are in meters along its right/down/forward axes. Missing poses are NaN.
        Press q in the preview to stop. Full transforms are in relative_poses.
        Calibration must match the camera and input resolution.
        """
        if marker_length_m is None or not np.isfinite(marker_length_m) or marker_length_m <= 0:
            raise ValueError("Set marker_length_m to the measured black-square side in meters.")
        if not isinstance(max_frames, int) or max_frames <= 0:
            raise ValueError("max_frames must be a positive integer.")
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), parameters
        )
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open {source!r}. Check the path or camera access.")

        initial_pose = None
        initial_frame = None
        records = []
        relative_poses = []  # Full 4x4 current-camera-to-initial-camera transforms
        is_live = isinstance(source, (int, np.integer))
        fps = capture.get(cv2.CAP_PROP_FPS)
        started = time.monotonic()

        try:
            for frame_index in range(max_frames):
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = (time.monotonic() - started if is_live else
                             frame_index / fps if np.isfinite(fps) and fps > 0 else np.nan)
                row = dict(frame=frame_index, time_s=timestamp, detected=False,
                           dx_m=np.nan, dy_m=np.nan, dz_m=np.nan,
                           distance_m=np.nan, rotation_deg=np.nan)
                transform = None
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = detector.detectMarkers(gray)
                status = "Target marker not detected"
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                    matches = np.flatnonzero(ids.flatten() == marker_id)
                    if matches.size:
                        pose = self.estimate_marker_pose(corners[matches[0]], marker_length_m)
                        if all(np.isfinite(value).all() for value in pose) and pose[1].reshape(3)[2] > 0:
                            if initial_pose is None:
                                initial_pose = tuple(value.copy() for value in pose)
                                initial_frame = frame_index
                            transform = self.relative_camera_motion(initial_pose, pose)
                            displacement = transform[:3, 3]
                            rotation_vector, _ = cv2.Rodrigues(transform[:3, :3])
                            row.update(detected=True, dx_m=displacement[0],
                                       dy_m=displacement[1], dz_m=displacement[2],
                                       distance_m=np.linalg.norm(displacement),
                                       rotation_deg=np.degrees(np.linalg.norm(rotation_vector)))
                            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                              *pose, marker_length_m / 2)
                            status = f"From start: {row['distance_m'] * 100:.1f} cm"
                        else:
                            status = "Invalid pose; measurement skipped"
                records.append(row)
                relative_poses.append(transform)
                if show_preview:
                    cv2.putText(frame, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
                    cv2.imshow("Camera motion - q to stop", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            capture.release()
            if show_preview:
                cv2.destroyAllWindows()

        columns = ["frame", "time_s", "detected", "dx_m", "dy_m", "dz_m", "distance_m", "rotation_deg"]
        results = pd.DataFrame(records, columns=columns)
        self.results = results
        self.relative_poses = relative_poses
        self.initial_frame = initial_frame
        self.summarize_motion()
        return self.results

    def summarize_motion(self):
        """Print measured displacement and whether the 30 cm target was reached."""
        valid = self.results.loc[self.results["detected"]]
        if valid.empty:
            print("No valid target-marker poses. Check marker ID, visibility, and calibration.")
            return
        print(f"Initial reference: frame {self.initial_frame}. "
              f"Valid poses: {len(valid)}/{len(self.results)}.")
        maximum = valid["distance_m"].max()
        print(f"Maximum displacement from start: {maximum:.3f} m")
        print(f"Last valid displacement: {valid['distance_m'].iloc[-1]:.3f} m")
        print("30 cm estimated displacement reached." if maximum >= 0.30 else
              "30 cm estimated displacement not reached; record a longer movement.")

    def save_motion(self, filename):
        """Save the most recent tracking results, including missing detections."""
        self.results.to_csv(filename, index=False)
        print(f"Saved {len(self.results)} frames to {Path(filename).resolve()}")

    def show_motion(self):
        """Plot displacement components and straight-line distance from start."""
        results = self.results
        if not results["detected"].any():
            print("No valid poses to plot.")
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for component in ["dx_m", "dy_m", "dz_m"]:
            axes[0].plot(results["frame"], results[component], label=component)
        axes[0].set(xlabel="Frame", ylabel="Displacement (m)",
                    title="Camera displacement in initial-camera axes")
        axes[0].legend()
        axes[1].plot(results["frame"], results["distance_m"], label="Distance from start")
        axes[1].axhline(0.30, color="red", linestyle="--", label="30 cm target")
        axes[1].set(xlabel="Frame", ylabel="Distance (m)", title="Distance from initial position")
        axes[1].legend()
        for axis in axes:
            axis.grid(True)
        plt.tight_layout()
        plt.show()
