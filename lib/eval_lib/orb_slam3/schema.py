from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from scipy.spatial.transform import Rotation

from eval_lib.output_schema import OutputSchema


@dataclass(frozen=True)
class OrbSlam3OutputSchema(OutputSchema):
    """Validated ORB-SLAM3 trajectory output."""

    timestamp: np.ndarray
    tx: np.ndarray
    ty: np.ndarray
    tz: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    qz: np.ndarray
    qw: np.ndarray

    def validate(self) -> None:
        self._validate_types()
        self._validate_non_empty()
        self._validate_shapes()
        self._validate_quaternion_norm()

    @classmethod
    def from_trajectory_file(
        cls,
        filename: str | Path,
        remove_bounds: bool = False,
        dtype: np.dtype = np.float64,
    ) -> Self:
        """Load ORB-SLAM3 samples from a file in timestamp tx ty tz qw qx qy qz order."""
        path = Path(filename)
        lines = path.read_text().replace(",", " ").replace("\t", " ").splitlines()
        if remove_bounds:
            lines = lines[100:-100]

        records: list[list[float]] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = [value for value in stripped.split(" ") if value]
            if len(parts) < 8:
                raise ValueError(
                    f"Expected at least 8 columns in trajectory file '{path}', got {len(parts)}: {stripped}"
                )
            records.append([float(value) for value in parts[:8]])

        if not records:
            raise ValueError(f"Trajectory file '{path}' did not contain any samples.")

        data = np.asarray(records, dtype=dtype)
        return cls(
            timestamp=data[:, 0],
            tx=data[:, 1],
            ty=data[:, 2],
            tz=data[:, 3],
            qx=data[:, 5],
            qy=data[:, 6],
            qz=data[:, 7],
            qw=data[:, 4],
        )

    def select(self, indices: np.ndarray) -> Self:
        """Return a new schema containing only the selected sample indices."""
        return OrbSlam3OutputSchema(
            timestamp=self.timestamp[indices],
            tx=self.tx[indices],
            ty=self.ty[indices],
            tz=self.tz[indices],
            qx=self.qx[indices],
            qy=self.qy[indices],
            qz=self.qz[indices],
            qw=self.qw[indices],
        )

    def translations_xyz(self) -> np.ndarray:
        """Return translations in stacked xyz form."""
        return np.column_stack([self.tx, self.ty, self.tz]).astype(np.float64, copy=False)

    def quaternions_xyzw(self) -> np.ndarray:
        """Return quaternions in SciPy's scalar-last order."""
        return np.column_stack([self.qx, self.qy, self.qz, self.qw]).astype(np.float64, copy=False)

    def quaternions_wxyz(self) -> np.ndarray:
        """Return quaternions in evo's scalar-first order."""
        return np.column_stack([self.qw, self.qx, self.qy, self.qz]).astype(np.float64, copy=False)

    def _validate_types(self) -> None:
        values = (
            self.timestamp,
            self.tx,
            self.ty,
            self.tz,
            self.qx,
            self.qy,
            self.qz,
            self.qw,
        )
        if not all(isinstance(value, np.ndarray) for value in values):
            raise TypeError("All OrbSlam3Output fields must be numpy arrays.")

        if not np.issubdtype(self.timestamp.dtype, np.floating):
            raise TypeError(f"Field 'timestamp' must be a floating-point array, got {self.timestamp.dtype}")

        if self.timestamp.dtype.itemsize < np.dtype(np.float64).itemsize:
            raise TypeError(
                f"Field 'timestamp' must use float64-compatible precision for nanosecond values, got {self.timestamp.dtype}"
            )

        for name, value in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], values[1:]):
            if not np.issubdtype(value.dtype, np.floating):
                raise TypeError(f"Field '{name}' must be a floating-point array, got {value.dtype}")

    def _validate_non_empty(self) -> None:
        if self.timestamp.size == 0:
            raise ValueError("OrbSlam3OutputSchema cannot be empty.")

    def _validate_shapes(self) -> None:
        shapes = [
            self.timestamp.shape,
            self.tx.shape,
            self.ty.shape,
            self.tz.shape,
            self.qx.shape,
            self.qy.shape,
            self.qz.shape,
            self.qw.shape,
        ]
        if not all(shape == shapes[0] for shape in shapes):
            raise ValueError(f"All fields must have the same shape. Got shapes: {shapes}")

    def _validate_quaternion_norm(self) -> None:
        try:
            Rotation.from_quat(self.quaternions_xyzw())
        except ValueError as exc:
            raise ValueError("Quaternion fields must contain valid non-zero rotations.") from exc
