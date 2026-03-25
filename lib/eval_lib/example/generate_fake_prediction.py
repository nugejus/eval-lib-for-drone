from pathlib import Path

import click
import numpy as np

from eval_lib.orb_slam3.orb_slam3_output_schema import OrbSlam3OutputSchema


def _sample_boolean_mask(size: int, probability: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a boolean mask with the given activation probability."""
    return rng.random(size) < probability


def _sample_quaternion_noise(
    size: int,
    probability: float,
    angle_std_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample small random rotation quaternions for a subset of trajectory points."""
    quaternions = np.zeros((size, 4), dtype=np.float64)
    quaternions[:, 3] = 1.0

    active = _sample_boolean_mask(size, probability, rng)
    active_count = int(active.sum())
    if active_count == 0:
        return quaternions

    axes = rng.normal(size=(active_count, 3)).astype(np.float64)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    angles = rng.normal(loc=0.0, scale=angle_std_rad, size=active_count).astype(np.float64)
    half_angles = angles / 2.0

    quaternions[active, :3] = axes * np.sin(half_angles)[:, None]
    quaternions[active, 3] = np.cos(half_angles)
    return quaternions


def _multiply_quaternions(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Multiply quaternions in ``[x, y, z, w]`` format row by row."""
    result = np.empty_like(lhs, dtype=np.float64)

    result[:, 0] = lhs[:, 3] * rhs[:, 0] + lhs[:, 0] * rhs[:, 3] + lhs[:, 1] * rhs[:, 2] - lhs[:, 2] * rhs[:, 1]
    result[:, 1] = lhs[:, 3] * rhs[:, 1] + lhs[:, 1] * rhs[:, 3] + lhs[:, 2] * rhs[:, 0] - lhs[:, 0] * rhs[:, 2]
    result[:, 2] = lhs[:, 3] * rhs[:, 2] + lhs[:, 2] * rhs[:, 3] + lhs[:, 0] * rhs[:, 1] - lhs[:, 1] * rhs[:, 0]
    result[:, 3] = lhs[:, 3] * rhs[:, 3] - lhs[:, 0] * rhs[:, 0] - lhs[:, 1] * rhs[:, 1] - lhs[:, 2] * rhs[:, 2]

    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def _build_fake_prediction(
    ground_truth: OrbSlam3OutputSchema,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a fake prediction matrix from ground truth by injecting noise."""
    size = len(ground_truth.timestamp)
    prediction = np.column_stack(
        [
            ground_truth.timestamp,
            ground_truth.tx,
            ground_truth.ty,
            ground_truth.tz,
            ground_truth.qx,
            ground_truth.qy,
            ground_truth.qz,
            ground_truth.qw,
        ]
    ).astype(np.float64)

    small_position_mask = _sample_boolean_mask(size, probability=0.85, rng=rng)
    spike_position_mask = _sample_boolean_mask(size, probability=0.08, rng=rng)
    timestamp_mask = _sample_boolean_mask(size, probability=0.30, rng=rng)

    prediction[small_position_mask, 1:4] += rng.normal(
        loc=0.0,
        scale=0.02,
        size=(int(small_position_mask.sum()), 3),
    ).astype(np.float64)
    prediction[spike_position_mask, 1:4] += rng.normal(
        loc=0.0,
        scale=0.10,
        size=(int(spike_position_mask.sum()), 3),
    ).astype(np.float64)
    prediction[timestamp_mask, 0] += rng.normal(
        loc=0.0,
        scale=3_000_000.0,
        size=int(timestamp_mask.sum()),
    ).astype(np.float64)

    base_quaternions = prediction[:, 4:8]
    quaternion_noise = _sample_quaternion_noise(
        size=size,
        probability=0.65,
        angle_std_rad=0.03,
        rng=rng,
    )
    prediction[:, 4:8] = _multiply_quaternions(quaternion_noise, base_quaternions)

    return prediction


def _to_file_column_order(prediction: np.ndarray) -> np.ndarray:
    """Convert internal quaternion order ``qx qy qz qw`` to file order ``qw qx qy qz``."""
    return np.column_stack(
        [
            prediction[:, 0],
            prediction[:, 1],
            prediction[:, 2],
            prediction[:, 3],
            prediction[:, 7],
            prediction[:, 4],
            prediction[:, 5],
            prediction[:, 6],
        ]
    )


@click.command()
@click.argument("ground_truth_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option("--seed", type=int, default=7, show_default=True, help="Random seed for reproducible fake predictions.")
def main(ground_truth_path: Path, output_path: Path, seed: int) -> None:
    """Generate a fake ORB-SLAM3 prediction file from a ground-truth trajectory."""
    ground_truth = OrbSlam3OutputSchema.from_trajectory_file(ground_truth_path)
    rng = np.random.default_rng(seed)
    prediction = _to_file_column_order(_build_fake_prediction(ground_truth, rng))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_path,
        prediction,
        fmt="%.10f",
        header="timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []",
        comments="#",
    )

    print(f"Saved fake prediction to {output_path}")


if __name__ == "__main__":
    main()
