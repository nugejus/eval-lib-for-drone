import logging
from pathlib import Path

import click

from eval_lib.types_ import EvaluationResult
from eval_lib.orb_slam3.orb_slam3_config import OrbSlam3Config
from eval_lib.orb_slam3.schema import OrbSlam3OutputSchema

from eval_lib.evaluation_protocol import EvaluationProtocol
from eval_lib.evaluation_config import EvaluationConfig
from eval_lib.create_eval import create_eval

logging.basicConfig(
    level=logging.INFO, # Set level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)

logger = logging.getLogger(__name__)

@click.command()
@click.option("--pred_dir",type=Path)
@click.option("--gt_dir", type=Path)
@click.option("--rotation-weight", type=float, default=1.0, show_default=True)
def main(pred_dir, gt_dir, rotation_weight):
    """Load two trajectory files, run evaluation, and print the metrics."""

    config: EvaluationConfig = OrbSlam3Config(rotation_weight=rotation_weight)
    evaluator: EvaluationProtocol = create_eval(config=config)

    pred = OrbSlam3OutputSchema.from_trajectory_file(pred_dir)
    gt = OrbSlam3OutputSchema.from_trajectory_file(gt_dir)

    eval_result: EvaluationResult = evaluator.evaluate(pred, gt)

    evaluator.visualize(predicted=pred, ground_truth=gt)
    logging.info(f"Transaltion RMSE = {eval_result.translation_rmse}")
    logging.info(f"APE Translation RMSE = {eval_result.ape_translation_rmse}")
    logging.info(f"RPE Transaltion RMSE = {eval_result.rpe_translation_rmse}")
    logging.info(f"Pose Weighted Mean = {eval_result.pose_weighted_mean}")
    logging.info(f"Pose Energy = {eval_result.pose_energy}")
    


if __name__ == "__main__":
    main()
