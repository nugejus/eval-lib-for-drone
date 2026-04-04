import numpy as np


def translation_errors(t_pred: np.ndarray, t_gt: np.ndarray) -> np.ndarray:
    """Return Euclidean translation error for each aligned sample."""
    return np.linalg.norm(np.asarray(t_pred, dtype=np.float64) - np.asarray(t_gt, dtype=np.float64), axis=-1)


def translation_rmse(t_pred: np.ndarray, t_gt: np.ndarray) -> float:
    """Return RMSE of per-sample translation error."""
    errors = np.asarray(translation_errors(t_pred, t_gt), dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(errors))))
