from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OutputSchema(ABC):
    """Base class for validated model output containers.

    Concrete schemas store model-specific outputs and implement
    :meth:`validate` to enforce shape, type, and semantic constraints.
    """

    def __post_init__(self) -> None:
        self.validate()

    @abstractmethod
    def validate(self) -> None:
        """Validate the schema contents after initialization."""
