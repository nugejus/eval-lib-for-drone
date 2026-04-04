from eval_lib.orb_slam3.orb_slam3 import OrbSlam3
from eval_lib.orb_slam3.orb_slam3_config import OrbSlam3Config
from eval_lib.eval_kwargs import EvalKwargs

def create_orb_slam3(
        config: OrbSlam3Config,
        **kwargs: EvalKwargs
) -> OrbSlam3:
    """Create an ORB-SLAM3 evaluator from a typed config object."""

    return OrbSlam3(
        offset=config.offset,
        max_difference=config.max_difference,
        rotation_weight=config.rotation_weight,
    )
