from abc import ABC
from dataclasses import dataclass

from .types_ import ModelType

@dataclass(frozen=True)
class EvaluationConfig(ABC):
    """Base configuration object used to construct an evaluator."""

    type_ : ModelType
