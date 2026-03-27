from typing import Optional

import numpy as np
from matplotlib import pyplot as plt

from eval_lib.orb_slam3.orb_slam3_output_schema import OrbSlam3OutputSchema
from eval_lib.types_ import EvaluationResult


class OrbSlam3:
    """Evaluator for ORB-SLAM3 trajectories against ground truth."""

    def __init__(self, offset: float, max_difference: float) -> None:
        self.offset = float(offset)
        self.max_difference = float(max_difference)

    def evaluate(
        self,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> EvaluationResult:
        """Compute ORB-SLAM3 metrics after timestamp-aligning both trajectories."""
        predicted_aligned, ground_truth_aligned = self._align_trajectories(predicted, ground_truth)

        positional_rmse = self._get_positional_rmse(predicted_aligned, ground_truth_aligned)
        positional_drift = self._get_positional_drift(predicted_aligned, ground_truth_aligned)
        orientational_rmse = self._get_orientational_rmse(predicted_aligned, ground_truth_aligned)
        orientational_drift = self._get_orientational_drift(predicted_aligned, ground_truth_aligned)

        return EvaluationResult(
            positional_rmse=positional_rmse,
            positional_drift=positional_drift,
            orientational_rmse=orientational_rmse,
            orientational_drift=orientational_drift,
        )

    def visualize(
        self,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
        title: Optional[str] = "Trajectory Comparison",
        save_path: Optional[str] = None,
        show_plots: bool = True,
    ) -> None:
        """Plot aligned predicted and ground-truth trajectories and error curves."""
        predicted_aligned, ground_truth_aligned = self._align_trajectories(predicted, ground_truth)

        fig = plt.figure(figsize=(14, 10))

        ax1 = fig.add_subplot(221, projection="3d")
        self._plot_3d_trajectory(ax1, predicted_aligned, ground_truth_aligned, title or "Trajectory Comparison")

        ax2 = fig.add_subplot(222)
        self._plot_xy_trajectory(ax2, predicted_aligned, ground_truth_aligned)

        ax3 = fig.add_subplot(223)
        self._plot_position_errors(ax3, predicted_aligned, ground_truth_aligned)

        ax4 = fig.add_subplot(224)
        self._plot_orientation_errors(ax4, predicted_aligned, ground_truth_aligned)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    def _align_trajectories(
        self,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> tuple[OrbSlam3OutputSchema, OrbSlam3OutputSchema]:
        """Align both trajectories using greedy nearest-timestamp association."""
        matches = self._associate(
            first_timestamps=predicted.timestamp,
            second_timestamps=ground_truth.timestamp,
            offset=self.offset,
            max_difference=self.max_difference,
        )
        if not matches:
            raise ValueError(
                "No timestamp matches found between predicted and ground-truth trajectories. "
                f"Try adjusting offset={self.offset} or max_difference={self.max_difference}."
            )

        predicted_index_by_timestamp = {
            float(timestamp): index for index, timestamp in enumerate(predicted.timestamp.tolist())
        }
        ground_truth_index_by_timestamp = {
            float(timestamp): index for index, timestamp in enumerate(ground_truth.timestamp.tolist())
        }

        predicted_indices = np.asarray(
            [predicted_index_by_timestamp[timestamp] for timestamp, _ in matches],
            dtype=np.int64,
        )
        ground_truth_indices = np.asarray(
            [ground_truth_index_by_timestamp[timestamp] for _, timestamp in matches],
            dtype=np.int64,
        )

        return predicted.select(predicted_indices), ground_truth.select(ground_truth_indices)

    def _associate(
        self,
        first_timestamps: np.ndarray,
        second_timestamps: np.ndarray,
        offset: float,
        max_difference: float,
    ) -> list[tuple[float, float]]:
        """Return matched timestamp pairs within the configured time tolerance."""
        first_keys = [float(timestamp) for timestamp in first_timestamps.tolist()]
        second_keys = [float(timestamp) for timestamp in second_timestamps.tolist()]

        potential_matches = [
            (abs(first - (second + offset)), first, second)
            for first in first_keys
            for second in second_keys
            if abs(first - (second + offset)) < max_difference
        ]
        potential_matches.sort()

        remaining_first = set(first_keys)
        remaining_second = set(second_keys)
        matches: list[tuple[float, float]] = []
        for _, first, second in potential_matches:
            if first in remaining_first and second in remaining_second:
                remaining_first.remove(first)
                remaining_second.remove(second)
                matches.append((first, second))

        matches.sort()
        return matches

    def _plot_3d_trajectory(
        self,
        ax,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
        title: str,
    ) -> None:
        """Draw a 3D comparison of the aligned trajectories."""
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

    def _plot_xy_trajectory(
        self,
        ax,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> None:
        """Draw the XY projection of the aligned trajectories."""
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

    def _plot_position_errors(
        self,
        ax,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> None:
        """Draw per-sample positional error over time."""
        timestamps = ground_truth.timestamp
        pos_errors = self._compute_position_errors(predicted, ground_truth)

        ax.plot(timestamps, pos_errors, "r-", linewidth=2, alpha=0.7)
        ax.fill_between(timestamps, 0, pos_errors, alpha=0.3, color="red")

        rmse = np.sqrt(np.mean(pos_errors**2))
        ax.axhline(y=rmse, color="blue", linestyle="--", linewidth=2, label=f"RMSE: {rmse:.3f} m")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Position Error (m)")
        ax.set_title("Position Error Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_orientation_errors(
        self,
        ax,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> None:
        """Draw per-sample orientation error over time."""
        timestamps = ground_truth.timestamp
        angles = self._compute_orientation_errors(predicted, ground_truth)

        ax.plot(timestamps, angles, "r-", linewidth=2, alpha=0.7)
        ax.fill_between(timestamps, 0, angles, alpha=0.3, color="red")

        rmse = np.sqrt(np.mean(angles**2))
        ax.axhline(y=rmse, color="blue", linestyle="--", linewidth=2, label=f"RMSE: {rmse:.3f} rad")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Orientation Error (rad)")
        ax.set_title("Orientation Error Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _compute_position_errors(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.ndarray:
        """Compute Euclidean position error for each aligned sample."""
        return np.sqrt(
            (pred.tx - gt.tx) ** 2 +
            (pred.ty - gt.ty) ** 2 +
            (pred.tz - gt.tz) ** 2
        )

    def _compute_orientation_errors(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.ndarray:
        """Compute angular error for each aligned quaternion pair."""
        pred_q = np.column_stack([pred.qx, pred.qy, pred.qz, pred.qw])
        gt_q = np.column_stack([gt.qx, gt.qy, gt.qz, gt.qw])

        gt_q_inv = np.copy(gt_q)
        gt_q_inv[:, :3] *= -1

        q_rel = np.zeros_like(pred_q)
        for i in range(len(pred_q)):
            q_pred = pred_q[i]
            q_gt_inv = gt_q_inv[i]

            q_rel[i, 0] = q_pred[3] * q_gt_inv[0] + q_pred[0] * q_gt_inv[3] + q_pred[1] * q_gt_inv[2] - q_pred[2] * q_gt_inv[1]
            q_rel[i, 1] = q_pred[3] * q_gt_inv[1] + q_pred[1] * q_gt_inv[3] + q_pred[2] * q_gt_inv[0] - q_pred[0] * q_gt_inv[2]
            q_rel[i, 2] = q_pred[3] * q_gt_inv[2] + q_pred[2] * q_gt_inv[3] + q_pred[0] * q_gt_inv[1] - q_pred[1] * q_gt_inv[0]
            q_rel[i, 3] = q_pred[3] * q_gt_inv[3] - q_pred[0] * q_gt_inv[0] - q_pred[1] * q_gt_inv[1] - q_pred[2] * q_gt_inv[2]

        q_rel_norm = np.linalg.norm(q_rel, axis=1, keepdims=True)
        q_rel_normalized = q_rel / q_rel_norm
        return 2 * np.arccos(np.clip(np.abs(q_rel_normalized[:, 3]), -1.0, 1.0))

    def _get_positional_rmse(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.float32:
        """Return the root-mean-square positional error."""
        return np.float32(np.sqrt(np.mean(self._compute_position_errors(pred, gt) ** 2)))

    def _get_positional_drift(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.float32:
        """Return the change in positional error from start to end."""
        pred_final = np.asarray([pred.tx[-1], pred.ty[-1], pred.tz[-1]])
        gt_final = np.asarray([gt.tx[-1], gt.ty[-1], gt.tz[-1]])
        dpos_final = np.linalg.norm(pred_final - gt_final)

        pred_start = np.asarray([pred.tx[0], pred.ty[0], pred.tz[0]])
        gt_start = np.asarray([gt.tx[0], gt.ty[0], gt.tz[0]])
        dpos_start = np.linalg.norm(pred_start - gt_start)

        return np.float32(dpos_final - dpos_start)

    def _get_orientational_rmse(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.float32:
        """Return the root-mean-square orientation error."""
        angles = self._compute_orientation_errors(pred, gt)
        return np.float32(np.sqrt(np.mean(angles**2)))

    def _get_orientational_drift(
        self,
        pred: OrbSlam3OutputSchema,
        gt: OrbSlam3OutputSchema,
    ) -> np.float32:
        """Return the change in orientation error from start to end."""
        angles = self._compute_orientation_errors(pred, gt)
        return np.float32(angles[-1] - angles[0])
