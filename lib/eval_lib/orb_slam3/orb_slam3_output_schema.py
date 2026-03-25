from typing import Self
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from eval_lib.output_schema import OutputSchema


@dataclass(frozen=True)
class OrbSlam3OutputSchema(OutputSchema):
    """Validated ORB-SLAM3 trajectory output.

    The schema stores timestamped position and orientation arrays where each
    index corresponds to one trajectory sample.
    """

    timestamp: np.ndarray
    tx: np.ndarray
    ty: np.ndarray
    tz: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    qz: np.ndarray
    qw: np.ndarray

    def validate(self) -> None:
        """Validate the trajectory arrays stored in the schema."""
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
        """Load ORB-SLAM3 trajectory samples from a nanosecond-based text file.

        Expected column order:
        ``timestamp tx ty tz qw qx qy qz``
        """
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

    def _validate_types(self) -> None:
        """Validate that all fields are floating-point ``numpy.ndarray`` values."""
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
        """Validate that the schema contains at least one trajectory sample."""
        if self.timestamp.size == 0:
            raise ValueError("OrbSlam3OutputSchema cannot be empty.")

    def _validate_shapes(self) -> None:
        """Validate that all trajectory fields share the same shape."""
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
        """Validate that each quaternion has approximately unit norm."""
        q_norm = np.sqrt(self.qx**2 + self.qy**2 + self.qz**2 + self.qw**2)

        if not np.allclose(q_norm, 1.0, rtol=1e-4, atol=1e-4):
            invalid_indices = np.where(~np.isclose(q_norm, 1.0, rtol=1e-4, atol=1e-4))[0]
            raise ValueError(
                f"Quaternion must have unit norm. Found invalid norms at indices: {invalid_indices}\n"
                f"Problematic norms: {q_norm[invalid_indices]}"
            )
