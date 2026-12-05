"""Compare camera displacements against the recorded spacing between photos."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compare_distances(positions, step_in, marker_side_in=None, scale_steps=4):
    """Return the comparison table, marker side in inches, and comparison MAE.

    If the marker side is unknown, fit it using the first scale_steps nonzero
    reference distances and evaluate the error on the remaining frames.
    """
    if len(positions) < 2 or not np.isfinite(step_in) or step_in <= 0:
        raise ValueError("Provide at least two positions and a positive step length.")
    frames = np.arange(len(positions))
    components = positions[["dx", "dy", "dz"]].to_numpy()
    distance = np.linalg.norm(components, axis=1)
    expected_in = step_in * frames
    fit_frames = np.zeros(len(positions), dtype=bool)

    if marker_side_in is None:
        if not 1 <= scale_steps < len(positions) - 1:
            raise ValueError("Reserve at least one frame to fit scale and one to compare.")
        fit_frames = (frames > 0) & (frames <= scale_steps)
        fit_distance = distance[fit_frames]
        if not np.any(fit_distance > 0):
            raise ValueError("The scale fitting frames show no estimated displacement.")
        marker_side_in = (fit_distance @ expected_in[fit_frames]) / (fit_distance @ fit_distance)

    if not np.isfinite(marker_side_in) or marker_side_in <= 0:
        raise ValueError("The marker side length must be positive and finite.")

    report = pd.DataFrame(
        components * marker_side_in, columns=["dx_in", "dy_in", "dz_in"], index=positions.index
    )
    report.insert(0, "photo", positions["photo"])
    report["estimated_in"] = distance * marker_side_in
    report["expected_in"] = expected_in
    report["used_for_scale"] = fit_frames
    report["error_in"] = report["estimated_in"] - report["expected_in"]
    comparison_frames = (frames > 0) & ~fit_frames
    mae = report.loc[comparison_frames, "error_in"].abs().mean()
    return report, marker_side_in, mae


def show_distance_comparison(report):
    """Plot estimated and expected displacement and mark scale fitting frames."""
    distances = report[["expected_in", "estimated_in"]].rename(
        columns={"expected_in": "Recorded spacing", "estimated_in": "ArUco estimate"}
    )
    ax = distances.plot(
        marker="o", xlabel="Frame (timestamp order)", ylabel="Displacement from frame 0 (in)"
    )
    fitted = report.loc[report["used_for_scale"], "estimated_in"]
    if not fitted.empty:
        ax.scatter(fitted.index, fitted, facecolors="none", edgecolors="black",
                   s=100, label="Used to fit scale")
        ax.legend()
    plt.show()
