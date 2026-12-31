"""Two-point measurement data type.

This module contains the TwoPointMeasurement class for storing two-point function
measurements on a sphere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from firecrown.metadata_types import TwoPointHarmonic, TwoPointReal
from firecrown.utils import YAMLSerializable


@dataclass(frozen=True, kw_only=True)
class TwoPointMeasurement(YAMLSerializable):
    """Values and structural metadata for an extracted two-point SACC measurement.

    This includes the sequence of measured or supplied values, their covariance
    indices, and the covariance identifier, but not the covariance matrix itself.
    """

    data: npt.NDArray[np.float64]
    indices: npt.NDArray[np.int64]
    covariance_name: str
    metadata: TwoPointReal | TwoPointHarmonic

    def __post_init__(self) -> None:
        """Make sure the data and indices have the same shape."""
        if len(self.data.shape) != 1:
            raise ValueError("Data should be a 1D array.")

        if self.data.shape != self.indices.shape:
            raise ValueError("Data and indices should have the same shape.")

        if not isinstance(self.metadata, (TwoPointReal, TwoPointHarmonic)):
            raise ValueError(
                "Metadata should be an instance of TwoPointReal or TwoPointHarmonic."
            )

        if len(self.data) != self.metadata.n_observations():
            raise ValueError("Data and metadata should have the same length.")

    def __eq__(self, other: object) -> bool:
        """Equality test for TwoPointMeasurement objects."""
        if not isinstance(other, TwoPointMeasurement):
            return NotImplemented
        return (
            np.array_equal(self.data, other.data)
            and np.array_equal(self.indices, other.indices)
            and self.covariance_name == other.covariance_name
            and self.metadata == other.metadata
        )

    def is_real(self) -> bool:
        """Check whether the measurement is in real space."""
        return isinstance(self.metadata, TwoPointReal)

    def is_harmonic(self) -> bool:
        """Check whether the measurement is in harmonic space."""
        return isinstance(self.metadata, TwoPointHarmonic)
