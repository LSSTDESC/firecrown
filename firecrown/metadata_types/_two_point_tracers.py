"""Projected-field metadata types.

This module defines metadata derived from SACC tracers for use in constructing
two-point Sources. It provides a generic ProjectedField protocol and concrete
TomographicBin and CMBLensing implementations.
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from firecrown.metadata_types._measurements import Galaxies, CMB, Measurement
from firecrown.metadata_types._utils import TypeSource
from firecrown.utils import YAMLSerializable


@runtime_checkable
class ProjectedField(Protocol):
    """Protocol for projected-field metadata derived from a SACC tracer.

    Implementations provide metadata needed to construct a Source for either a
    galaxy tomographic bin or another projected observable.

    The protocol is intentionally defined in terms of instance attributes,
    which makes it directly compatible with frozen dataclasses such as
    ``TomographicBin`` and other simple data containers.

    :var bin_name: SACC tracer name for this projected field.
    :var measurements: Set of measurements supported by this projected field.
    :var type_source: TypeSource describing the source category of the data.
    """

    @property
    def bin_name(self) -> str:  # pragma: no cover - Protocol stub
        """Return the SACC tracer name."""

    @property
    def measurements(self) -> set[Measurement]:  # pragma: no cover - Protocol stub
        """Return the measurement types supported by this projected field."""

    @property
    def measurement_list(self) -> list[Measurement]:  # pragma: no cover - Protocol stub
        """Return the supported measurements as a sorted list."""

    @property
    def type_source(self) -> TypeSource:  # pragma: no cover - Protocol stub
        """Return the source category of the data."""


@dataclass(frozen=True, kw_only=True)
class TomographicBin(YAMLSerializable):
    """Named galaxy-bin descriptor for a two-point Source.

    It records the SACC tracer name, the redshift grid and sampled inferred
    redshift distribution, and the measurement types available for the bin.
    """

    bin_name: str
    z: np.ndarray
    dndz: np.ndarray
    measurements: set[Measurement]
    type_source: TypeSource = TypeSource.DEFAULT

    def __post_init__(self) -> None:
        """Validate the tomographic bin's name, calibration, and measurement types.

        - Make sure the z and dndz arrays have the same shape;
        - The measurement entries must be members of Measurement enum;
        - The bin_name should not be empty.
        """
        if self.z.shape != self.dndz.shape:
            raise ValueError("The z and dndz arrays should have the same shape.")

        for measurement in self.measurements:
            if not isinstance(measurement, Galaxies):
                raise ValueError("The measurement should be a Galaxies Measurement.")

        if self.bin_name == "":
            raise ValueError("The bin_name should not be empty.")

    def __eq__(self, other: object) -> bool:
        """Equality test for TomographicBin.

        Two TomographicBin objects are equal if they have equal bin_name, z,
        dndz, and measurements.

        If ``other`` is another concrete ``TomographicBin`` instance we perform
        the full array and set comparisons. If ``other`` implements the
        :class:`ProjectedField` protocol but is not a ``TomographicBin``, return False
        (they are distinct implementations). For unrelated types return
        ``NotImplemented`` so Python can try the reflected operation.
        """
        if isinstance(other, TomographicBin):
            return (
                self.bin_name == other.bin_name
                and np.array_equal(self.z, other.z)
                and np.array_equal(self.dndz, other.dndz)
                and self.measurements == other.measurements
            )

        # Another ProjectedField implementation: intentionally
        # considered not equal to this concrete TomographicBin implementation.
        if isinstance(other, ProjectedField):
            return False

        # Allow Python to attempt other.__eq__(self)
        return NotImplemented

    @property
    def measurement_list(self) -> list[Measurement]:
        """Get the measurements as a sorted list."""
        return sorted(self.measurements)
        # Exact same concrete type: compare contents


# Backward-compatible name for the bin descriptor, not just its dN/dz array.
InferredGalaxyZDist = TomographicBin


@dataclass(frozen=True, kw_only=True)
class CMBLensing(YAMLSerializable):
    """Projected-field metadata for CMB lensing.

    This object exposes the ProjectedField interface
    (``bin_name``, ``measurements``, ``type_source``) and additionally
    stores the redshift of the last-scattering surface as ``z_lss``.

    The only measurement supported by this projected field by default is
    :data:`firecrown.metadata_types._measurements.CMB.CONVERGENCE`.
    """

    bin_name: str
    z_lss: float
    measurements: set[Measurement] = field(default_factory=lambda: {CMB.CONVERGENCE})
    type_source: TypeSource = TypeSource.DEFAULT

    def __post_init__(self) -> None:
        """Validate the CMB lensing projected-field metadata.

        - Ensure bin_name is not empty;
        - Ensure z_lss is a finite non-negative number; and
        - Ensure measurements contain valid Measurement members.
        """
        if self.bin_name == "":
            raise ValueError("The bin_name should not be empty.")

        if not isinstance(self.z_lss, (int, float)) or not np.isfinite(self.z_lss):
            raise ValueError("z_lss must be a finite float value.")

        if self.z_lss <= 0:
            raise ValueError("z_lss must be positive.")

        for measurement in self.measurements:
            if not isinstance(measurement, CMB):
                raise ValueError("The measurement should be a CMB Measurement.")

    def __eq__(self, other: object) -> bool:
        """Equality semantics for CMBLensing.

        Two CMBLensing instances are equal if they have the same bin_name,
        z_lss, measurements and type_source. If ``other`` implements the
        ProjectedField protocol but is not a CMBLensing instance, return False.
        For unrelated types, return NotImplemented.
        """
        if isinstance(other, CMBLensing):
            return (
                self.bin_name == other.bin_name
                and self.z_lss == other.z_lss
                and self.measurements == other.measurements
                and self.type_source == other.type_source
            )

        if isinstance(other, ProjectedField):
            return False

        return NotImplemented

    @property
    def measurement_list(self) -> list[Measurement]:
        """Get the measurements as a sorted list."""
        return sorted(self.measurements)
