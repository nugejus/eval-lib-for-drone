import numpy as np
from scipy.spatial.transform import Rotation


def rotation_angle_rad(q_pred: np.ndarray, q_gt: np.ndarray) -> float | np.ndarray:
    """Return the relative rotation angle in radians for one or more quaternion pairs."""
    pred = Rotation.from_quat(np.asarray(q_pred, dtype=np.float64))
    gt = Rotation.from_quat(np.asarray(q_gt, dtype=np.float64))
    angles = np.linalg.norm((pred * gt.inv()).as_rotvec(), axis=-1)
    return float(angles) if np.ndim(angles) == 0 else angles


def rotation_rmse_rad(q_pred: np.ndarray, q_gt: np.ndarray) -> float:
    """Return RMSE of per-sample rotation-angle error."""
    angles = np.asarray(rotation_angle_rad(q_pred, q_gt), dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(angles))))
