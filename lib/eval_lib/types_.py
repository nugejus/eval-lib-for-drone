from enum import StrEnum
from dataclasses import dataclass

import numpy as np

class ModelType(StrEnum):
    """Identifiers for supported evaluator families."""

    ORB_SLAM3 = "orb_slam3"

@dataclass(frozen=True)
class EvaluationResult:
    """Container for metrics returned by an evaluation run."""

    positional_rmse : np.float32 | None = None
    positional_drift : np.float32 | None = None
    orientational_rmse : np.float32 | None = None
    orientational_drift : np.float32 | None = None
    precision : np.float32 | None = None
    recall : np.float32 | None = None
