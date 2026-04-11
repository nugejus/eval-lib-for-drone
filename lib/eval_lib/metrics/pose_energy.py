import numpy as np

from eval_lib.metrics.rotation import rotation_angle_rad


NANOSECONDS_TO_SECONDS = 1e-9


def pose_weighted_error(
    t_pred: np.ndarray,
    t_gt: np.ndarray,
    q_pred: np.ndarray,
    q_gt: np.ndarray,
    rotation_weight: float,
) -> np.ndarray:
    """Return per-sample weighted pose error m_k = ||dt||^2 + lambda * theta^2."""
    translation_sq = np.sum(
        np.square(np.asarray(t_pred, dtype=np.float64) - np.asarray(t_gt, dtype=np.float64)),
        axis=-1,
    )
    rotation_sq = np.square(np.asarray(rotation_angle_rad(q_pred, q_gt), dtype=np.float64))
    return translation_sq + (float(rotation_weight) * rotation_sq)


def pose_energy(
    timestamps: np.ndarray,
    t_pred: np.ndarray,
    t_gt: np.ndarray,
    q_pred: np.ndarray,
    q_gt: np.ndarray,
    rotation_weight: float,
    time_scale: float = NANOSECONDS_TO_SECONDS,
) -> float:
    """Integrate weighted pose error over time using timestamp deltas."""
    errors = pose_weighted_error(t_pred, t_gt, q_pred, q_gt, rotation_weight)
    dt = np.diff(np.asarray(timestamps, dtype=np.float64), prepend=float(timestamps[0])) * float(time_scale)
    return float(np.sum(errors * dt))
