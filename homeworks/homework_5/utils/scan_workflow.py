"""Run the calibrated two-view and video reconstructions used by HW5."""

from pathlib import Path

import cv2
import pandas as pd

from .reconstruction import Reconstruction3D
from .scan_inputs import CALIBRATION_VIDEOS, OBJECT_OUTLINES
from .scene_tracks import track_scene
from .video_calibration import calibrate_video


def calibrate_cameras(data_dir):
    """Calibrate each capture folder once for all of its object videos."""
    root = Path(data_dir)
    return {folder: calibrate_video(root / folder / name)
            for folder, name in CALIBRATION_VIDEOS.items()}


def track_videos(data_dir, calibrations, stride=6):
    """Load each known object scan and track it with its folder calibration."""
    videos = {}
    for folder, calibration in calibrations.items():
        for path in sorted((Path(data_dir) / folder).glob("*.mp4")):
            if path.stem not in OBJECT_OUTLINES:
                continue
            tracks, foreground, decoded = track_scene(
                path, calibration["image_size"], OBJECT_OUTLINES[path.stem], stride=stride
            )
            model = Reconstruction3D(calibration["camera_matrix"], calibration["dist_coeffs"],
                                     str(calibration["path"]))
            videos[path.stem] = dict(path=path, tracks=tracks, foreground=foreground,
                                     decoded=decoded, model=model, stride=stride)
            print(f"{path.stem}: tracked {decoded} frames, sampled {tracks.frame.nunique()}, "
                  f"identified {len(foreground)} object feature IDs.", flush=True)
    missing = set(OBJECT_OUTLINES) - videos.keys()
    if missing:
        raise FileNotFoundError(f"Missing object video(s): {', '.join(sorted(missing))}")
    return videos


def _select_pair(model, tracks, foreground, stride):
    model.prepare_tracks(tracks)
    frames = sorted(frame for frame in model.frames if frame % stride == 0)
    best = None
    for first_frame in frames[::4]:
        for gap in (3, 5, 8, 12):
            second_frame = first_frame + gap * stride
            if second_frame not in model.frames:
                continue
            try:
                seed = model._triangulate_seed(first_frame, second_frame, 2.0, 1.5)
            except (ValueError, cv2.error):
                continue
            points = seed["points"]
            is_object = points.point_id.isin(foreground)
            count = int(is_object.sum())
            angle = points.loc[is_object, "ray_angle_deg"].median() if count else 0
            score = (count * min(angle, 10), count, len(points))
            if best is None or score > best[0]:
                best = score, first_frame, second_frame
    if best is None or best[0][1] < 8:
        raise ValueError("No candidate pair recovered eight object landmarks with parallax.")
    _, first_frame, second_frame = best
    return model.reconstruct_two_frames(
        tracks, first_frame, second_frame, min_angle_deg=1.5
    )


def reconstruct_pairs(videos):
    """Choose and reconstruct one two-view seed per object video."""
    return {name: _select_pair(scan["model"], scan["tracks"], scan["foreground"], scan["stride"])
            for name, scan in videos.items()}


def reconstruct_sequences(videos, pairs):
    """Register pose keyframes throughout each video and compare common object IDs."""
    for name, scan in videos.items():
        print(f"Registering {name}", flush=True)
        model, pair = scan["model"], pairs[name]
        gaps = tuple(scan["stride"] * n for n in (4, 6, 3, 8, 2, 1))
        sequence = model.reconstruct_video(
            scan["tracks"], seed_result=pair, seed_gaps=gaps,
            max_error_px=4.0, min_inlier_fraction=0.25,
        )
        comparison = model.compare_reconstructions(pair, sequence)
        scan.update(pair=pair, sequence=sequence,
                    comparison=comparison.loc[comparison.point_id.isin(scan["foreground"])])


def summarize(videos):
    """Return one row per scan with coverage and like-for-like object errors."""
    rows = []
    for name, scan in videos.items():
        pair, sequence = scan["pair"], scan["sequence"]
        foreground, comparison = scan["foreground"], scan["comparison"]
        primary = sequence["components"][0]
        pair_object = pair["points"].loc[lambda p: p.point_id.isin(foreground)]
        primary_object = primary["points"].point_id.isin(foreground)
        rows.append(dict(
            video=name, decoded=scan["decoded"], pose_keyframes=len(sequence["coverage"]),
            registered=int(sequence["coverage"].registered.sum()), maps=len(sequence["components"]),
            seed_a=pair["seed_frames"][0], seed_b=pair["seed_frames"][1],
            shared_tracks=pair["shared_tracks"], pair_points=len(pair_object),
            seed_parallax_deg=pair_object.ray_angle_deg.median(),
            primary_frames=len(primary["poses"]), video_points=int(primary_object.sum()),
            common=len(comparison),
            pair_error_px=comparison.pair_error_same_views_px.median(),
            video_error_px=comparison.multi_error_same_views_px.median(),
            change_in_seed_baselines=comparison.displacement_arbitrary_units.median(),
        ))
    return pd.DataFrame(rows).set_index("video")
