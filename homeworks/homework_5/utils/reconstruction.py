"""Sparse two-view and incremental multi-view reconstruction of tracked points.

World-to-camera poses use X_camera = R @ X_world + t. Scale is arbitrary.
Disconnected track segments produce SEPARATE maps, never an invented alignment.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Reconstruction3D:
    def __init__(self, camera_matrix, dist_coeffs=None, camera_source="provided intrinsics"):
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
        if (self.camera_matrix.shape != (3, 3) or not np.isfinite(self.camera_matrix).all()
                or self.camera_matrix[0, 0] <= 0 or self.camera_matrix[1, 1] <= 0
                or not np.allclose(self.camera_matrix[2], [0, 0, 1])):
            raise ValueError("camera_matrix must be a finite pinhole calibration matrix.")
        self.dist_coeffs = None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
        self.camera_source = camera_source
        self.focal_scale = float(np.mean(np.diag(self.camera_matrix)[:2]))

    @classmethod
    def from_video(cls, video_path, calibration_path=None, focal_length_35mm=24.0):
        """Read image dimensions and load calibration OR explicitly approximate K.

        Approximation assumes the supplied 35mm-equivalent focal length applies
        to the delivered video's diagonal, square pixels, a centered principal
        point, and zero residual distortion. The default is a provisional 1x
        main-camera assumption, NOT measured iPhone/video calibration. Cropping,
        zoom and stabilization can invalidate it. All results remain up to scale.
        """
        capture = cv2.VideoCapture(str(video_path))
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read video: {video_path}")
            height, width = frame.shape[:2]
        finally:
            capture.release()
        if calibration_path is not None:
            with np.load(calibration_path) as saved:
                if "image_size" in saved and tuple(saved["image_size"]) != (width, height):
                    raise ValueError("Calibration resolution differs from video resolution.")
                return cls(saved["camera_matrix"], saved["dist_coeffs"], str(calibration_path))
        if not np.isfinite(focal_length_35mm) or focal_length_35mm <= 0:
            raise ValueError("Equivalent focal length must be positive.")
        focal = np.hypot(width, height) * focal_length_35mm / np.hypot(36, 24)
        matrix = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])
        label = (f"APPROXIMATE: {focal_length_35mm:g} mm-equivalent diagonal assumption; "
                 "centered principal point; zero distortion; unverified video crop")
        print(label)
        print("Camera matrix:\n", matrix)
        return cls(matrix, np.zeros(5), label)

    def undistort_points(self, pixels):
        """Return normalized camera rays (x=X/Z, y=Y/Z), not pixel coordinates."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pixels, self.camera_matrix, self.dist_coeffs).reshape(-1, 2)

    def prepare_tracks(self, tracks):
        """Match the observations in two frames by point ID."""
        data = pd.read_csv(tracks) if isinstance(tracks, (str, Path)) else tracks.copy()
        required = {"frame", "point_id", "tracked", "x_px", "y_px"}
        if not required.issubset(data.columns):
            raise ValueError(f"Tracks need columns {sorted(required)}")
        if data.duplicated(["frame", "point_id"]).any():
            raise ValueError("Duplicate (frame, point_id) observations.")
        if not data["tracked"].isin([True, False, 0, 1]).all():
            raise ValueError("tracked must contain boolean values.")
        self.all_frames = sorted(int(f) for f in data.frame.unique())
        data = data.loc[data.tracked.astype(bool)].copy()
        if not np.isfinite(data[["x_px", "y_px"]].to_numpy()).all():
            raise ValueError("Tracked coordinates must be finite.")
        if data.empty:
            raise ValueError("No valid observations.")
        data[["nx", "ny"]] = self.undistort_points(data[["x_px", "y_px"]])
        self.frames = {int(f): g.set_index("point_id") for f, g in data.groupby("frame")}
        self.observations = {int(i): g.set_index("frame") for i, g in data.groupby("point_id")}
        return data

    def get_correspondences(self, frame1, frame2):
        """Return shared IDs and normalized points in exactly the same order."""
        if frame1 not in self.frames or frame2 not in self.frames:
            raise ValueError("One requested frame has no valid tracked points.")
        a, b = self.frames[frame1], self.frames[frame2]
        ids = a.index.intersection(b.index).to_numpy(dtype=int)
        return ids, a.loc[ids, ["nx", "ny"]].to_numpy(), b.loc[ids, ["nx", "ny"]].to_numpy()

    @staticmethod
    def triangulate_points(proj_matrix1, proj_matrix2, points1, points2):
        """DLT triangulation. Points must match the projection matrices' units.

        This pipeline uses normalized points with [R|t], WITHOUT multiplying K.
        With ideal pixel points, the caller instead needs K@[R|t].
        """
        a = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
        b = np.asarray(points2, dtype=np.float64).reshape(-1, 2)
        if len(a) != len(b) or not len(a):
            raise ValueError("Provide equal, nonempty sets of corresponding 2D points.")
        h = cv2.triangulatePoints(np.asarray(proj_matrix1, dtype=np.float64),
                                 np.asarray(proj_matrix2, dtype=np.float64), a.T, b.T).T
        valid = np.isfinite(h).all(axis=1) & (np.abs(h[:, 3]) > 1e-12)
        xyz = np.full((len(h), 3), np.nan)
        xyz[valid] = h[valid, :3] / h[valid, 3, None]
        return xyz

    def reprojection_errors(self, xyz, pose, normalized):
        """Return ideal-image pixel errors and camera depths, accounting for fx/fy."""
        camera = (pose[:, :3] @ np.asarray(xyz).reshape(-1, 3).T).T + pose[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            projected = camera[:, :2] / camera[:, 2, None]
        delta = (projected - np.asarray(normalized).reshape(-1, 2)) @ self.camera_matrix[:2, :2].T
        return np.linalg.norm(delta, axis=1), camera[:, 2]

    @staticmethod
    def _ray_angle(pose1, pose2, normalized1, normalized2):
        a = np.c_[normalized1, np.ones(len(normalized1))] @ pose1[:, :3]
        b = np.c_[normalized2, np.ones(len(normalized2))] @ pose2[:, :3]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip(np.sum(a*b, axis=1), -1, 1)))

    def estimate_relative_pose(self, points1, points2, max_error_px=2.0):
        """RANSAC essential matrix and positive-depth relative-pose recovery."""
        if len(points1) < 8:
            raise ValueError("Need at least eight shared tracks for a robust initialization.")
        if self._rotation_only(points1, points2):
            raise ValueError("A rotation alone explains this pair; translation/depth is not observable.")
        cv2.setRNGSeed(566)
        essential, mask = cv2.findEssentialMat(
            points1, points2, np.eye(3), method=cv2.RANSAC, prob=.999,
            threshold=max_error_px/self.focal_scale,
        )
        if essential is None or mask is None:
            raise ValueError("Essential-matrix estimation failed.")
        best = None
        for E in np.asarray(essential).reshape(-1, 3, 3):
            number, rotation, translation, inliers = cv2.recoverPose(
                E, points1, points2, np.eye(3), mask=mask.copy())
            if best is None or number > best[0]:
                best = number, rotation, translation, inliers.ravel().astype(bool)
        if best is None or best[0] < 8:
            raise ValueError("Too few positive-depth pose inliers; try another pair.")
        return np.c_[best[1], best[2]], best[3]

    def _rotation_only(self, points1, points2):
        """Reject effectively pure rotation using robust alignment of unit rays."""
        a = np.c_[points1, np.ones(len(points1))]
        b = np.c_[points2, np.ones(len(points2))]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        rng = np.random.default_rng(566)
        samples = [np.arange(len(a))] + [rng.choice(len(a), 3, replace=False) for _ in range(40)]
        for indices in samples:
            u, _, vt = np.linalg.svd(a[indices].T @ b[indices])
            rotation = vt.T @ u.T
            if np.linalg.det(rotation) < 0:
                vt[-1] *= -1
                rotation = vt.T @ u.T
            predicted = a @ rotation.T
            if (predicted[:, 2] <= 0).any():
                continue
            error = np.linalg.norm(
                (predicted[:, :2]/predicted[:, 2, None]-points2)
                @ self.camera_matrix[:2, :2].T, axis=1)
            if np.mean(error < .5) >= .9 and np.median(error) < .15:
                return True
        return False

    def reconstruct_two_frames(self, tracks, frame1=30, frame2=60,
                               max_error_px=2.0, min_angle_deg=1.0):
        """Initialize one map: first camera is [I|0], second baseline has unit length."""
        if frame1 == frame2:
            raise ValueError("Select two different frames.")
        self.prepare_tracks(tracks)
        result = self._triangulate_seed(
            int(frame1), int(frame2), max_error_px, min_angle_deg
        )
        self.two_view = result
        point_count = len(result["points"])
        median_error = result["points"]["mean_error_px"].median()
        print(
            f"Frames {frame1}/{frame2}: {result['shared_tracks']} shared tracks "
            f"-> {point_count} 3D points; median reprojection error {median_error:.3f} px."
        )
        return result

    def estimate_camera_pose(self, frame, landmarks, max_error_px=2.0, min_inlier_fraction=.5):
        """Register a frame in the current map using 3D-to-2D matches."""
        rows = self.frames.get(frame)
        if rows is None:
            return None
        ids = [int(i) for i in rows.index if int(i) in landmarks]
        if len(ids) < 6:
            return None
        xyz = np.array([landmarks[i] for i in ids], dtype=np.float64)
        uv = rows.loc[ids, ["nx", "ny"]].to_numpy()
        cv2.setRNGSeed(566)
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz, uv, np.eye(3), None, iterationsCount=200,
            reprojectionError=max_error_px/self.focal_scale, confidence=.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        minimum = max(6, int(np.ceil(len(ids) * min_inlier_fraction)))
        if not success or inliers is None or len(inliers) < minimum:
            return None
        selected = inliers.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(xyz[selected], uv[selected], np.eye(3), None, rvec, tvec)
        rotation, _ = cv2.Rodrigues(rvec)
        pose = np.c_[rotation, tvec]
        errors, depths = self.reprojection_errors(xyz[selected], pose, uv[selected])
        if not np.isfinite(pose).all() or (depths <= 0).any() or np.median(errors) > max_error_px:
            return None
        return pose

    def triangulate_multiview(self, point_id, poses, max_error_px=2.0, min_angle_deg=1.0):
        """Linear multi-view DLT with fixed poses and iterative outlier removal.

        This refines point positions, not the camera poses jointly; it is NOT
        bundle adjustment. At most 20 temporally spread observations are used.
        """
        obs = self.observations[point_id]
        frames = sorted(set(obs.index) & set(poses))
        if len(frames) < 2:
            return None
        if len(frames) > 20:
            frames = [frames[i] for i in np.linspace(0, len(frames)-1, 20, dtype=int)]
        for _ in range(3):
            if len(frames) < 2:
                return None
            normals = obs.loc[frames, ["nx", "ny"]].to_numpy()
            projections = np.stack([poses[f] for f in frames])
            rays = np.einsum("ni,nij->nj", np.c_[normals, np.ones(len(frames))],
                             projections[:, :, :3])
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            max_angle = np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))
            if max_angle < min_angle_deg:
                return None
            equations = normals[:, :, None] * projections[:, 2:3] - projections[:, :2]
            _, _, vt = np.linalg.svd(equations.reshape(-1, 4), full_matrices=False)
            h = vt[-1]
            if abs(h[3]) < 1e-12:
                return None
            xyz = h[:3]/h[3]
            camera = projections[:, :, :3] @ xyz + projections[:, :, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                projected = camera[:, :2] / camera[:, 2, None]
            delta = (projected - normals) @ self.camera_matrix[:2, :2].T
            errors = np.linalg.norm(delta, axis=1)
            good = np.isfinite(errors) & (camera[:, 2] > 0) & (errors <= max_error_px)
            if good.all():
                return xyz, len(frames), float(errors.mean()), float(max_angle)
            frames = [f for f, keep in zip(frames, good) if keep]
        return None

    def _grow_component(self, seed, allowed_frames, max_error_px, min_angle_deg,
                        min_inlier_fraction=.5):
        poses = {f: p.copy() for f, p in seed["poses"].items()}
        landmarks = {int(r.point_id): np.array([r.x, r.y, r.z]) for r in seed["points"].itertuples()}
        # Work outward from the seed in both directions, retrying rejected views
        # after new landmarks become available. No independent unit translations.
        for _ in range(3):
            added = 0
            pending = sorted(set(allowed_frames)-set(poses),
                             key=lambda f: min(abs(f-g) for g in poses))
            for frame in pending:
                pose = self.estimate_camera_pose(frame, landmarks, max_error_px, min_inlier_fraction)
                if pose is None:
                    continue
                poses[frame] = pose
                added += 1
                for point_id in self.frames[frame].index:
                    point_id = int(point_id)
                    if point_id in landmarks:
                        continue
                    point = self.triangulate_multiview(point_id, poses, max_error_px, min_angle_deg)
                    if point is not None:
                        landmarks[point_id] = point[0]
            if not added:
                break
        rows = []
        for point_id in landmarks:
            refined = self.triangulate_multiview(point_id, poses, max_error_px, min_angle_deg)
            if refined is not None:
                xyz, views, error, angle = refined
                rows.append(dict(point_id=point_id, x=xyz[0], y=xyz[1], z=xyz[2],
                                 views=views, mean_error_px=error, ray_angle_deg=angle))
        table = pd.DataFrame(rows, columns=seed["points"].columns)
        return dict(points=table, poses=poses, seed_frames=seed["seed_frames"],
                    camera_source=self.camera_source, scale=seed["scale"])

    def reconstruct_video(self, tracks, seed_result=None, max_error_px=2.0,
                          min_angle_deg=1.0, max_components=30,
                          seed_gaps=(15, 10, 20, 30, 5), min_inlier_fraction=.5):
        """Attempt every frame in the tracks, preserving separate maps across gaps.

        Camera poses are registered by PnP in each component's common scale.
        Disconnected components have independent coordinate frames AND scales.
        A failed registration is reported, never replaced by an invented pose.
        """
        self.prepare_tracks(tracks)
        original_pair = seed_result if seed_result is not None else getattr(self, "two_view", None)
        if original_pair is None:
            raise ValueError("Run reconstruct_two_frames() or provide seed_result first.")
        self.two_view = original_pair
        remaining = set(self.frames)
        components = []
        rejected_seeds = set()
        while remaining and len(components) < max_components:
            if not components:
                seed = original_pair
            else:
                seed = None
                for first_frame in sorted(remaining):
                    if first_frame in rejected_seeds:
                        continue
                    for gap in seed_gaps:
                        second_frame = first_frame + gap
                        if second_frame not in remaining:
                            continue
                        try:
                            seed = self._triangulate_seed(
                                first_frame, second_frame, max_error_px, min_angle_deg
                            )
                            break
                        except (ValueError, cv2.error):
                            continue
                    if seed is not None:
                        break
                    rejected_seeds.add(first_frame)
                if seed is None:
                    break
            component = self._grow_component(seed, remaining, max_error_px, min_angle_deg,
                                             min_inlier_fraction)
            component["component"] = len(components)
            components.append(component)
            remaining -= set(component["poses"])
            print(f"Component {len(components)-1}: {len(component['poses'])} registered frames, "
                  f"{len(component['points'])} points. Seed {component['seed_frames']}.")
        self.two_view = original_pair
        coverage = []
        lookup = {f: i for i, c in enumerate(components) for f in c["poses"]}
        for frame in self.all_frames:
            component = lookup.get(frame, -1)
            coverage.append(dict(frame=frame, component=component, registered=component >= 0,
                                 status="registered" if component >= 0 else
                                 "no tracked points" if frame not in self.frames else "insufficient reliable geometry"))
        result = dict(components=components, coverage=pd.DataFrame(coverage),
                      camera_source=self.camera_source)
        self.video_result = result
        print(f"Registered {len(lookup)}/{len(self.all_frames)} frames in {len(components)} separate map(s).")
        print("Each map has its own coordinate system and scale.")
        return result

    def _triangulate_seed(self, first_frame, second_frame, max_error_px, min_angle_deg):
        ids, first_points, second_points = self.get_correspondences(first_frame, second_frame)
        second_pose, pose_inliers = self.estimate_relative_pose(
            first_points, second_points, max_error_px
        )
        first_pose = np.c_[np.eye(3), np.zeros(3)]
        xyz = self.triangulate_points(first_pose, second_pose, first_points, second_points)
        first_error, first_depth = self.reprojection_errors(xyz, first_pose, first_points)
        second_error, second_depth = self.reprojection_errors(xyz, second_pose, second_points)
        angles = self._ray_angle(first_pose, second_pose, first_points, second_points)
        keep = (
            pose_inliers
            & np.isfinite(xyz).all(axis=1)
            & (first_depth > 0)
            & (second_depth > 0)
            & (first_error <= max_error_px)
            & (second_error <= max_error_px)
            & (angles >= min_angle_deg)
        )
        if keep.sum() < 8:
            raise ValueError(
                f"Only {keep.sum()} reliable triangulated points. Try another pair or calibration."
            )

        points = pd.DataFrame(xyz[keep], columns=["x", "y", "z"])
        points.insert(0, "point_id", ids[keep])
        points["views"] = 2
        points["mean_error_px"] = (first_error[keep] + second_error[keep]) / 2
        points["ray_angle_deg"] = angles[keep]
        return {
            "points": points,
            "poses": {first_frame: first_pose, second_frame: second_pose},
            "seed_frames": (first_frame, second_frame),
            "shared_tracks": len(ids),
            "camera_source": self.camera_source,
            "scale": "arbitrary; seed baseline=1",
        }

    def compare_reconstructions(self, two_view, video_result):
        """Compare common IDs in component 0: same origin, axes and seed scale."""
        multi = video_result["components"][0]
        if tuple(two_view["seed_frames"]) != tuple(multi["seed_frames"]):
            raise ValueError("Comparison needs the same initialization gauge.")
        a = two_view["points"].set_index("point_id")
        b = multi["points"].set_index("point_id")
        ids = a.index.intersection(b.index)
        rows = []
        for i in ids:
            old = a.loc[i, ["x", "y", "z"]].to_numpy(dtype=float)
            new = b.loc[i, ["x", "y", "z"]].to_numpy(dtype=float)
            # Evaluate both positions on the SAME registered observations.
            obs = self.observations[int(i)]
            old_errors, new_errors = [], []
            for frame in set(obs.index) & set(multi["poses"]):
                uv = obs.loc[frame, ["nx", "ny"]].to_numpy(dtype=float)
                eo, zo = self.reprojection_errors(old, multi["poses"][frame], uv)
                en, zn = self.reprojection_errors(new, multi["poses"][frame], uv)
                if zo[0] > 0 and zn[0] > 0 and np.isfinite([eo[0], en[0]]).all():
                    old_errors.append(eo[0])
                    new_errors.append(en[0])
            rows.append(dict(point_id=int(i), displacement_arbitrary_units=np.linalg.norm(new-old),
                             registered_observations=len(old_errors),
                             pair_error_same_views_px=np.mean(old_errors) if old_errors else np.nan,
                             multi_error_same_views_px=np.mean(new_errors) if new_errors else np.nan))
        self.comparison = pd.DataFrame(rows, columns=[
            "point_id", "displacement_arbitrary_units", "registered_observations",
            "pair_error_same_views_px", "multi_error_same_views_px",
        ])
        print(f"Compared {len(rows)} common points in the SAME seed coordinate system.")
        return self.comparison

    def show_frame_pair(self, video_path, result):
        """Display the selected original images with accepted matching point IDs."""
        capture = cv2.VideoCapture(str(video_path))
        fig, axes = plt.subplots(1, 2, figsize=(8, 7))
        ids = result["points"].point_id.to_numpy()
        try:
            for ax, frame in zip(axes, result["seed_frames"]):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read frame {frame}.")
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                obs = self.frames[frame].loc[ids]
                ax.scatter(obs.x_px, obs.y_px, s=15, c=ids, cmap="tab20")
                ax.set_title(f"Frame {frame}")
                ax.axis("off")
            plt.tight_layout()
            plt.show()
        finally:
            capture.release()
            plt.close(fig)

    def colorize_points(self, result, video_path, frame_transform=None):
        """Sample each landmark's actual RGB color from a registered observation."""
        maps = result.get("components", [result])
        requests = {}
        for component in maps:
            table = component["points"]
            for row_index, point in table.iterrows():
                observations = self.observations[int(point.point_id)]
                available = sorted(set(observations.index) & set(component["poses"]))
                if available:
                    frame = available[len(available)//2]
                    uv = observations.loc[frame, ["x_px", "y_px"]].to_numpy(dtype=float)
                    requests.setdefault(int(frame), []).append((table, row_index, uv))
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open color source: {video_path}")
            next_frame = 0
            for frame, items in sorted(requests.items()):
                if frame - next_frame > 48:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                else:
                    for _ in range(frame - next_frame):
                        capture.grab()
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read color source frame {frame}.")
                next_frame = frame + 1
                if frame_transform is not None:
                    image = frame_transform(image)
                for table, row_index, (x, y) in items:
                    x = int(np.clip(round(x), 0, image.shape[1]-1))
                    y = int(np.clip(round(y), 0, image.shape[0]-1))
                    # Median of a small patch avoids one-pixel compression noise.
                    patch = image[max(0,y-1):y+2, max(0,x-1):x+2]
                    rgb = np.median(patch.reshape(-1, 3), axis=0)[::-1]
                    table.loc[row_index, ["red", "green", "blue"]] = rgb
        finally:
            capture.release()
        return result

    def show_reconstruction(self, result, title=None, largest_only=False,
                            video_path=None, size=560, rotation_frames=48):
        """Show actual colored 3D points rotating on a white notebook canvas.

        No charts or files are created. This is a sparse point rendering, not a
        filled mesh or a generated bottle. Disconnected maps remain separate.
        """
        import base64
        import io
        from PIL import Image, ImageDraw
        from IPython.display import HTML, display

        maps = result.get("components", [result])
        if largest_only and maps:
            maps = [max(maps, key=lambda component: len(component["points"]))]
        if not maps:
            print("No reconstructed points to display.")
            return
        if size < 64 or rotation_frames < 2:
            raise ValueError("Use size >= 64 and at least two rotation frames.")
        if video_path is not None:
            self.colorize_points({"components": maps}, video_path)
        for component in maps:
            table = component["points"]
            if table.empty:
                continue
            xyz = table[["x", "y", "z"]].to_numpy(dtype=float, copy=True)
            xyz -= (xyz.max(axis=0)+xyz.min(axis=0))/2
            radius = max(np.linalg.norm(xyz, axis=1).max(), 1e-6)
            scale = size*.42/radius
            if {"red", "green", "blue"}.issubset(table.columns):
                colors = table[["red", "green", "blue"]].fillna(90).to_numpy().clip(0,255).astype(np.uint8)
            else:
                colors = np.full((len(xyz), 3), 90, dtype=np.uint8)
            frames = []
            for angle in np.linspace(0, 2*np.pi, rotation_frames, endpoint=False):
                rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                                     [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
                rotated = xyz @ rotation.T
                pixels = rotated[:, :2]*scale + size/2
                canvas = Image.new("RGB", (size, size), "white")
                draw = ImageDraw.Draw(canvas)
                # Preserve camera y-down orientation; draw farther points first.
                for i in np.argsort(rotated[:, 2])[::-1]:
                    x, y = pixels[i]
                    color = tuple(int(c) for c in colors[i])
                    draw.ellipse((x-2.5, y-2.5, x+2.5, y+2.5), fill=color)
                frames.append(canvas)
            buffer = io.BytesIO()
            frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                           duration=90, loop=0, disposal=2)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            display(HTML(f'<img src="data:image/gif;base64,{encoded}" '
                         f'width="{size}" height="{size}" alt="Rotating sparse 3D reconstruction" />'))

    def show_comparison(self, two_view, video_result):
        """Compare identical point IDs in the identical seed coordinate frame."""
        comparison = self.compare_reconstructions(two_view, video_result)
        if comparison.empty:
            print("No common points remain to compare.")
            return comparison
        ids = comparison.point_id.to_numpy()
        tables = [two_view["points"].set_index("point_id").loc[ids],
                  video_result["components"][0]["points"].set_index("point_id").loc[ids]]
        together = np.vstack([t[["x", "y", "z"]].to_numpy() for t in tables])
        center = (together.max(axis=0)+together.min(axis=0))/2
        radius = max(np.ptp(together, axis=0).max()/2, 1e-3)
        fig = plt.figure(figsize=(13, 4))
        for i, (table, title) in enumerate(zip(tables, ["Two-view points", "Same IDs, multi-view refinement"])):
            ax = fig.add_subplot(1, 3, i+1, projection="3d")
            ax.scatter(*table[["x", "y", "z"]].to_numpy().T, c=ids, cmap="tab20", s=15)
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]-radius, center[1]+radius)
            ax.set_zlim(center[2]-radius, center[2]+radius)
            ax.set_box_aspect((1, 1, 1))
            ax.set(title=title, xlabel="X (arbitrary)", ylabel="Y (arbitrary)", zlabel="Z (arbitrary)")
        ax = fig.add_subplot(1, 3, 3)
        ax.bar(["Two view", "Multi-view"],
               [comparison.pair_error_same_views_px.median(), comparison.multi_error_same_views_px.median()])
        ax.set(title="Median per-point mean error\non identical registered observations", ylabel="Pixels")
        plt.tight_layout()
        plt.show()
        plt.close(fig)
        print("These are fitting errors on reused observations, not independent accuracy measurements.")
        return comparison

