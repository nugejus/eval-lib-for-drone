from dataclasses import dataclass

from eval_lib.types_ import ModelType
from eval_lib.evaluation_config import EvaluationConfig

@dataclass(frozen=True)
class OrbSlam3Config(EvaluationConfig):
    """Configuration for constructing the ORB-SLAM3 evaluator."""

    type_: ModelType = ModelType.ORB_SLAM3
    offset: float = 0.0
    max_difference: float = 20_000_000.0
    rotation_weight: float = 1.0
