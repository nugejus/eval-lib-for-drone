import numpy as np

from eval_lib.orb_slam3.schema import OrbSlam3OutputSchema


def _load_evo():
    try:
        from evo.core import geometry
        from evo.core import metrics
        from evo.core.trajectory import PoseTrajectory3D
    except ImportError as exc:
        raise ImportError(
            "evo is required for trajectory alignment and baseline metrics. Install the project dependencies first."
        ) from exc

    return geometry, metrics, PoseTrajectory3D


def _to_evo_trajectory(schema: OrbSlam3OutputSchema):
    _, _, pose_trajectory_3d = _load_evo()
    return pose_trajectory_3d(
        positions_xyz=schema.translations_xyz(),
        orientations_quat_wxyz=schema.quaternions_wxyz(),
        timestamps=schema.timestamp.astype(np.float64, copy=True),
    )


def _from_evo_trajectory(traj) -> OrbSlam3OutputSchema:
    positions = np.asarray(traj.positions_xyz, dtype=np.float64)
    quaternions = np.asarray(traj.orientations_quat_wxyz, dtype=np.float64)
    return OrbSlam3OutputSchema(
        timestamp=np.asarray(traj.timestamps, dtype=np.float64),
        tx=positions[:, 0],
        ty=positions[:, 1],
        tz=positions[:, 2],
        qx=quaternions[:, 1],
        qy=quaternions[:, 2],
        qz=quaternions[:, 3],
        qw=quaternions[:, 0],
    )


def align_trajectory(
    predicted: OrbSlam3OutputSchema,
    ground_truth: OrbSlam3OutputSchema,
) -> tuple[OrbSlam3OutputSchema, OrbSlam3OutputSchema]:
    """Align the predicted trajectory to ground truth with evo's Umeyama implementation."""
    geometry, _, _ = _load_evo()
    predicted_traj = _to_evo_trajectory(predicted)
    ground_truth_traj = _to_evo_trajectory(ground_truth)
    try:
        predicted_traj.align(ground_truth_traj, correct_scale=False)
    except geometry.GeometryException:
        predicted_traj.align_origin(ground_truth_traj)
    return _from_evo_trajectory(predicted_traj), _from_evo_trajectory(ground_truth_traj)


def translation_baseline_metrics(
    predicted: OrbSlam3OutputSchema,
    ground_truth: OrbSlam3OutputSchema,
) -> tuple[float, float | None]:
    """Return evo APE/RPE translation RMSE for an already-associated trajectory pair."""
    _, metrics, _ = _load_evo()
    ground_truth_traj = _to_evo_trajectory(ground_truth)
    predicted_traj = _to_evo_trajectory(predicted)

    ape_metric = metrics.APE(metrics.PoseRelation.translation_part)
    ape_metric.process_data((ground_truth_traj, predicted_traj))
    ape_rmse = float(ape_metric.get_statistic(metrics.StatisticsType.rmse))

    if ground_truth_traj.num_poses < 2:
        return ape_rmse, None

    rpe_metric = metrics.RPE(metrics.PoseRelation.translation_part)
    rpe_metric.process_data((ground_truth_traj, predicted_traj))
    rpe_rmse = float(rpe_metric.get_statistic(metrics.StatisticsType.rmse))
    return ape_rmse, rpe_rmse
