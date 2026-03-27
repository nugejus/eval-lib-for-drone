from eval_lib.evaluation_config import EvaluationConfig
from eval_lib.evaluation_protocol import EvaluationProtocol
from eval_lib.eval_kwargs import EvalKwargs
from eval_lib.types_ import ModelType

from eval_lib.orb_slam3.factory import create_orb_slam3


def create_eval(
        config: EvaluationConfig,
        **kwargs: EvalKwargs
) -> EvaluationProtocol:
    """Create an evaluator instance for the supplied configuration."""

    if config.type_ == ModelType.ORB_SLAM3:
        return create_orb_slam3(config, **kwargs)
    
    else:
        raise ValueError(f"Unknown type of model type {config.type_}")
