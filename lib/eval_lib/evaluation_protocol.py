from typing import Protocol, Optional

from eval_lib.types_ import EvaluationResult
from eval_lib.output_schema import OutputSchema

class EvaluationProtocol(Protocol):
    """Common interface implemented by evaluation backends."""

    def evaluate(
        self,
        predicted: OutputSchema,
        ground_truth: OutputSchema
    ) -> EvaluationResult:
        """Compute evaluation metrics for predictions against ground truth."""
        ...

    def visualize(
        self,
        predicted: OutputSchema,
        ground_truth: OutputSchema,
        title: Optional[str] = "Trajectory Comparison",
        save_path: Optional[str] = None,
        show_plots: bool = True
    ) -> None:
        """Render a visualization comparing predictions with ground truth."""
