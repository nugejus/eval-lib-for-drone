from enum import StrEnum
from dataclasses import dataclass

class ModelType(StrEnum):
    """Identifiers for supported evaluator families."""

    ORB_SLAM3 = "orb_slam3"

@dataclass(frozen=True)
class EvaluationResult:
    """Container for metrics returned by an evaluation run."""

    translation_rmse: float | None = None
    rotation_rmse_rad: float | None = None
    ape_translation_rmse: float | None = None
    rpe_translation_rmse: float | None = None
    pose_weighted_mean: float | None = None
    pose_energy: float | None = None
