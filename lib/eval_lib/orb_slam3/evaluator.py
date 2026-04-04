from typing import Optional

import numpy as np

from eval_lib.association import associate_timestamp_indices
from eval_lib.backends import align_trajectory, translation_baseline_metrics
from eval_lib.metrics import pose_energy, pose_weighted_error, rotation_rmse_rad, translation_rmse
from eval_lib.orb_slam3.schema import OrbSlam3OutputSchema
from eval_lib.types_ import EvaluationResult


class OrbSlam3:
    """Evaluator for ORB-SLAM3 trajectories against ground truth."""

    def __init__(self, offset: float, max_difference: float, rotation_weight: float = 1.0) -> None:
        self.offset = float(offset)
        self.max_difference = float(max_difference)
        self.rotation_weight = float(rotation_weight)

    def evaluate(
        self,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> EvaluationResult:
        """Compute aligned trajectory metrics and weighted pose energy."""
        predicted_aligned, ground_truth_aligned = self._prepare_trajectories(predicted, ground_truth)

        translations_pred = predicted_aligned.translations_xyz()
        translations_gt = ground_truth_aligned.translations_xyz()
        quaternions_pred = predicted_aligned.quaternions_xyzw()
        quaternions_gt = ground_truth_aligned.quaternions_xyzw()

        weighted_errors = pose_weighted_error(
            translations_pred,
            translations_gt,
            quaternions_pred,
            quaternions_gt,
            self.rotation_weight,
        )
        ape_translation_rmse, rpe_translation_rmse = translation_baseline_metrics(
            predicted_aligned,
            ground_truth_aligned,
        )

        return EvaluationResult(
            translation_rmse=translation_rmse(translations_pred, translations_gt),
            rotation_rmse_rad=rotation_rmse_rad(quaternions_pred, quaternions_gt),
            ape_translation_rmse=ape_translation_rmse,
            rpe_translation_rmse=rpe_translation_rmse,
            pose_weighted_mean=float(np.mean(weighted_errors)),
            pose_energy=pose_energy(
                ground_truth_aligned.timestamp,
                translations_pred,
                translations_gt,
                quaternions_pred,
                quaternions_gt,
                self.rotation_weight,
            ),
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
        from eval_lib.visualization import visualize_trajectory_comparison

        predicted_aligned, ground_truth_aligned = self._prepare_trajectories(predicted, ground_truth)
        visualize_trajectory_comparison(
            predicted=predicted_aligned,
            ground_truth=ground_truth_aligned,
            title=title,
            save_path=save_path,
            show_plots=show_plots,
        )

    def _prepare_trajectories(
        self,
        predicted: OrbSlam3OutputSchema,
        ground_truth: OrbSlam3OutputSchema,
    ) -> tuple[OrbSlam3OutputSchema, OrbSlam3OutputSchema]:
        predicted_indices, ground_truth_indices = associate_timestamp_indices(
            predicted.timestamp,
            ground_truth.timestamp,
            offset=self.offset,
            max_difference=self.max_difference,
        )
        predicted_matched = predicted.select(predicted_indices)
        ground_truth_matched = ground_truth.select(ground_truth_indices)
        return align_trajectory(predicted_matched, ground_truth_matched)
