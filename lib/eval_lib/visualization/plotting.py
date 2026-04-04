from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib import pyplot as plt

from eval_lib.metrics.rotation import rotation_angle_rad
from eval_lib.metrics.translation import translation_errors
from eval_lib.orb_slam3.schema import OrbSlam3OutputSchema


def visualize_trajectory_comparison(
    predicted: OrbSlam3OutputSchema,
    ground_truth: OrbSlam3OutputSchema,
    title: Optional[str] = "Trajectory Comparison",
    save_path: Optional[str] = None,
    show_plots: bool = True,
) -> None:
    """Render aligned trajectories and per-sample error curves."""
    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(221, projection="3d")
    _plot_3d_trajectory(ax1, predicted, ground_truth, title or "Trajectory Comparison")

    ax2 = fig.add_subplot(222)
    _plot_xy_trajectory(ax2, predicted, ground_truth)

    ax3 = fig.add_subplot(223)
    _plot_position_errors(ax3, predicted, ground_truth)

    ax4 = fig.add_subplot(224)
    _plot_orientation_errors(ax4, predicted, ground_truth)

    plt.tight_layout()

    if save_path:
        plt.savefig(Path(save_path), dpi=300, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def _plot_3d_trajectory(ax, predicted: OrbSlam3OutputSchema, ground_truth: OrbSlam3OutputSchema, title: str) -> None:
    ax.plot(ground_truth.tx, ground_truth.ty, ground_truth.tz, "b-", linewidth=2, label="Ground Truth", alpha=0.8)
    ax.plot(predicted.tx, predicted.ty, predicted.tz, "r-", linewidth=2, label="Predicted", alpha=0.8)
    ax.scatter(ground_truth.tx[0], ground_truth.ty[0], ground_truth.tz[0], c="green", s=100, marker="o", label="Start", zorder=5)
    ax.scatter(ground_truth.tx[-1], ground_truth.ty[-1], ground_truth.tz[-1], c="green", s=100, marker="^", label="End", zorder=5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"{title} - 3D View")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _plot_xy_trajectory(ax, predicted: OrbSlam3OutputSchema, ground_truth: OrbSlam3OutputSchema) -> None:
    ax.plot(ground_truth.tx, ground_truth.ty, "b-", linewidth=2, label="Ground Truth", alpha=0.8)
    ax.plot(predicted.tx, predicted.ty, "r-", linewidth=2, label="Predicted", alpha=0.8)
    ax.scatter(ground_truth.tx[0], ground_truth.ty[0], c="green", s=100, marker="o", label="Start", zorder=5)
    ax.scatter(ground_truth.tx[-1], ground_truth.ty[-1], c="green", s=100, marker="^", label="End", zorder=5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("XY Projection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis("equal")


def _plot_position_errors(ax, predicted: OrbSlam3OutputSchema, ground_truth: OrbSlam3OutputSchema) -> None:
    errors = translation_errors(predicted.translations_xyz(), ground_truth.translations_xyz())
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    ax.plot(ground_truth.timestamp, errors, "r-", linewidth=2, alpha=0.7)
    ax.fill_between(ground_truth.timestamp, 0, errors, alpha=0.3, color="red")
    ax.axhline(y=rmse, color="blue", linestyle="--", linewidth=2, label=f"RMSE: {rmse:.3f} m")
    ax.set_xlabel("Time")
    ax.set_ylabel("Position Error (m)")
    ax.set_title("Position Error Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _plot_orientation_errors(ax, predicted: OrbSlam3OutputSchema, ground_truth: OrbSlam3OutputSchema) -> None:
    angles = np.asarray(
        rotation_angle_rad(predicted.quaternions_xyzw(), ground_truth.quaternions_xyzw()),
        dtype=np.float64,
    )
    rmse = float(np.sqrt(np.mean(np.square(angles))))
    ax.plot(ground_truth.timestamp, angles, "r-", linewidth=2, alpha=0.7)
    ax.fill_between(ground_truth.timestamp, 0, angles, alpha=0.3, color="red")
    ax.axhline(y=rmse, color="blue", linestyle="--", linewidth=2, label=f"RMSE: {rmse:.3f} rad")
    ax.set_xlabel("Time")
    ax.set_ylabel("Orientation Error (rad)")
    ax.set_title("Orientation Error Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
