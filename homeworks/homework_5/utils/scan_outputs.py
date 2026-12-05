"""Save visual checks and colored point clouds for the HW5 reconstructions."""

from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .video_calibration import processing_frame


def _object_map(result, foreground):
    selected = result["points"].loc[lambda p: p.point_id.isin(foreground)].copy()
    return {**result, "points": selected}


def _cloud_text(points):
    stream = StringIO()
    stream.write(
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    if not points.empty:
        values = points[["x", "y", "z", "red", "green", "blue"]].to_numpy()
        np.savetxt(stream, values, fmt="%.8g %.8g %.8g %d %d %d")
    return stream.getvalue()


def _point_colors(ids):
    return plt.colormaps["tab20"](np.asarray(ids) % 20)


def scan_figure(name, scan, pair, primary):
    """Show verified matching tracks and both object clouds in the seed frame."""
    figure = plt.figure(figsize=(9, 8), layout="constrained")
    figure.suptitle(name)
    ids = pair["points"].point_id.to_numpy()
    examples = ids[np.linspace(0, len(ids) - 1, 6, dtype=int)]
    model = scan["model"]
    capture = cv2.VideoCapture(str(scan["path"]))
    try:
        for number, frame in enumerate(pair["seed_frames"], 1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"{scan['path']}: cannot read frame {frame}.")
            image = processing_frame(image)
            ax = figure.add_subplot(2, 2, number)
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            obs = model.frames[frame].loc[ids]
            ax.scatter(obs.x_px, obs.y_px, s=17, c=_point_colors(ids),
                       edgecolors="white", linewidths=0.35)
            for point_id, point in obs.loc[examples].iterrows():
                ax.annotate(str(point_id), (point.x_px, point.y_px), xytext=(3, 3),
                            textcoords="offset points", fontsize=6, color="#111827",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
            ax.set_title(f"Frame {frame} · {len(ids)} matched object tracks")
            ax.axis("off")
    finally:
        capture.release()

    tables = [pair["points"], primary["points"]]
    coordinates = [table[["x", "z", "y"]].to_numpy() * [1, 1, -1] for table in tables]
    extent = np.vstack(coordinates)
    low, high = np.percentile(extent, [1, 99], axis=0)
    center = (low + high) / 2
    radius = max(np.max(high - low) * 0.55, 1e-6)
    titles = ["Two views", "Video · seed-connected map"]
    for number, (table, xyz, title) in enumerate(zip(tables, coordinates, titles), 3):
        ax = figure.add_subplot(2, 2, number, projection="3d")
        visible = (np.abs(xyz - center) <= radius).all(axis=1)
        ax.scatter(*xyz[visible].T, c=_point_colors(table.point_id[visible]), s=12, depthshade=False)
        for setter, midpoint in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(midpoint - radius, midpoint + radius)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=17, azim=-65)
        ax.set(title=f"{title} ({len(table)} points)", xlabel="x", ylabel="depth z", zlabel="up −y")
    return figure


def show_scan_preview(videos, name):
    """Display one frame comparison and animate its seed-connected object cloud."""
    from IPython.display import Image, display

    scan = videos[name]
    pair = _object_map(scan["pair"], scan["foreground"])
    primary = _object_map(scan["sequence"]["components"][0], scan["foreground"])
    figure = scan_figure(name, scan, pair, primary)
    with BytesIO() as output:
        figure.savefig(output, format="png", dpi=85)
        plt.close(figure)
        display(Image(data=output.getvalue(), alt=f"Two-view and video reconstruction of {name}"))

    model = scan["model"]
    model.colorize_points(primary, scan["path"], processing_frame)
    model.show_reconstruction(primary, size=420, rotation_frames=36)


def save_scan_outputs(videos, output_dir, show=True):
    """Save a comparison figure, PLY files, and the full set of local object maps."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, scan in videos.items():
        pair = _object_map(scan["pair"], scan["foreground"])
        sequence = scan["sequence"]
        local_maps = [_object_map(component, scan["foreground"])
                      for component in sequence["components"]]
        primary = local_maps[0]
        stem = name.lower()
        figure = scan_figure(name, scan, pair, primary)
        figure.savefig(folder / f"{stem}-comparison.svg", dpi=135)
        if show:
            plt.show()
        plt.close(figure)

        populated = [component for component in local_maps if not component["points"].empty]
        scan["model"].colorize_points({"components": [pair, *populated]},
                                     scan["path"], processing_frame)
        (folder / f"{stem}-two-view.ply").write_text(_cloud_text(pair["points"]), encoding="ascii")
        (folder / f"{stem}-video.ply").write_text(_cloud_text(primary["points"]), encoding="ascii")
        with ZipFile(folder / f"{stem}-local-maps.zip", "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("frame-coverage.csv", sequence["coverage"].to_csv(index=False))
            for component in populated:
                archive.writestr(f"map-{component['component']:02d}.ply",
                                 _cloud_text(component["points"]))
