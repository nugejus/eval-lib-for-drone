import numpy as np


def associate_timestamp_indices(
    first_timestamps: np.ndarray,
    second_timestamps: np.ndarray,
    offset: float,
    max_difference: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unique index pairs for timestamps matched within the given tolerance."""
    first_keys = [float(timestamp) for timestamp in first_timestamps.tolist()]
    second_keys = [float(timestamp) for timestamp in second_timestamps.tolist()]

    potential_matches = [
        (abs(first - (second + offset)), first_index, second_index)
        for first_index, first in enumerate(first_keys)
        for second_index, second in enumerate(second_keys)
        if abs(first - (second + offset)) < max_difference
    ]
    potential_matches.sort()

    remaining_first = set(range(len(first_keys)))
    remaining_second = set(range(len(second_keys)))
    first_indices: list[int] = []
    second_indices: list[int] = []

    for _, first_index, second_index in potential_matches:
        if first_index in remaining_first and second_index in remaining_second:
            remaining_first.remove(first_index)
            remaining_second.remove(second_index)
            first_indices.append(first_index)
            second_indices.append(second_index)

    if not first_indices:
        raise ValueError(
            "No timestamp matches found between predicted and ground-truth trajectories. "
            f"Try adjusting offset={offset} or max_difference={max_difference}."
        )

    order = np.argsort(np.asarray(first_indices, dtype=np.int64))
    return (
        np.asarray(first_indices, dtype=np.int64)[order],
        np.asarray(second_indices, dtype=np.int64)[order],
    )
