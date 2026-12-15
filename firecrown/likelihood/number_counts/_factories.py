"""Factory classes for number counts sources and systematics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from firecrown.likelihood.number_counts._args import NumberCountsArgs
from firecrown.likelihood.number_counts._source import NumberCounts
from firecrown.likelihood.number_counts._systematics import (
    ConstantMagnificationBiasSystematic,
    LinearBiasSystematic,
    MagnificationBiasSystematic,
    PTNonLinearBiasSystematic,
    SpecZStretch,
)
from firecrown.likelihood_base import (
    PhotoZShiftandStretchFactory,
    PhotoZShiftFactory,
    SourceGalaxySelectFieldFactory,
    SourceGalaxySystematic,
)
from firecrown.metadata_types import ProjectedField, TomographicBin, TypeSource


class LinearBiasSystematicFactory(BaseModel):
    """Factory class for LinearBiasSystematic objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["LinearBiasSystematicFactory"],
        Field(description="The type of the systematic."),
    ] = "LinearBiasSystematicFactory"

    def create(self, bin_name: str) -> LinearBiasSystematic:
        """Create a LinearBiasSystematic object with the given tracer name."""
        return LinearBiasSystematic(bin_name)

    def create_global(self) -> LinearBiasSystematic:
        """Create a LinearBiasSystematic object with the given tracer name."""
        raise ValueError("LinearBiasSystematic cannot be global.")


class PTNonLinearBiasSystematicFactory(BaseModel):
    """Factory class for PTNonLinearBiasSystematic objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["PTNonLinearBiasSystematicFactory"],
        Field(description="The type of the systematic."),
    ] = "PTNonLinearBiasSystematicFactory"

    def create(self, bin_name: str) -> PTNonLinearBiasSystematic:
        """Create a PTNonLinearBiasSystematic object with the given tracer name.

        :param bin_name: the name of the bin
        :returns: the created PTNonLinearBiasSystematic object
        """
        return PTNonLinearBiasSystematic(bin_name)

    def create_global(self) -> PTNonLinearBiasSystematic:
        """Create a global PTNonLinearBiasSystematic object."""
        return PTNonLinearBiasSystematic()


class MagnificationBiasSystematicFactory(BaseModel):
    """Factory class for MagnificationBiasSystematic objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["MagnificationBiasSystematicFactory"],
        Field(description="The type of the systematic."),
    ] = "MagnificationBiasSystematicFactory"

    def create(self, bin_name: str) -> MagnificationBiasSystematic:
        """Create a MagnificationBiasSystematic object with the given tracer name.

        :param bin_name: the name of the bin
        :returns: the created MagnificationBiasSystematic object
        """
        return MagnificationBiasSystematic(bin_name)

    def create_global(self) -> MagnificationBiasSystematic:
        """Required by the interface, but raises an error.

        MagnificationBiasSystematic systematics cannot be global.
        """
        raise ValueError("MagnificationBiasSystematic cannot be global.")


class ConstantMagnificationBiasSystematicFactory(BaseModel):
    """Factory class for ConstantMagnificationBiasSystematic objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["ConstantMagnificationBiasSystematicFactory"],
        Field(description="The type of the systematic."),
    ] = "ConstantMagnificationBiasSystematicFactory"

    def create(self, bin_name: str) -> ConstantMagnificationBiasSystematic:
        """Create a ConstantMagnificationBiasSystematic object.

        :param bin_name: the name of the bin
        :returns: the created ConstantMagnificationBiasSystematic object
        """
        return ConstantMagnificationBiasSystematic(bin_name)

    def create_global(self) -> ConstantMagnificationBiasSystematic:
        """Required by the interface, but raises an error.

        ConstantMagnificationBiasSystematic systematics cannot be global.
        """
        raise ValueError("ConstantMagnificationBiasSystematic cannot be global.")


class SpecZStretchFactory(BaseModel):
    """Factory class for SpecZStretch objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["SpecZStretchFactory"],
        Field(description="The type of the systematic."),
    ] = "SpecZStretchFactory"

    kernel: Annotated[
        Literal["gaussian", "lorentzian"],
        Field(description="The kernel of the Fingers-of-God convolution."),
    ] = "gaussian"

    def create(self, bin_name: str) -> SpecZStretch:
        """Create a SpecZStretch object with the given tracer name.

        :param bin_name: the name of the bin
        :returns: the created SpecZStretch object
        """
        return SpecZStretch(bin_name, kernel=self.kernel)

    def create_global(self) -> SpecZStretch:
        """Required by the interface, but raises an error.

        SpecZStretch systematics cannot be global.
        """
        raise ValueError("SpecZStretch cannot be global.")


NumberCountsSystematicFactory = Annotated[
    PhotoZShiftFactory
    | PhotoZShiftandStretchFactory
    | LinearBiasSystematicFactory
    | PTNonLinearBiasSystematicFactory
    | MagnificationBiasSystematicFactory
    | ConstantMagnificationBiasSystematicFactory
    | SourceGalaxySelectFieldFactory
    | SpecZStretchFactory,
    Field(discriminator="type", union_mode="left_to_right"),
]


def _as_number_counts_systematic(
    systematic: Any,
) -> SourceGalaxySystematic[NumberCountsArgs]:
    """Bind a systematic created by a domain-agnostic factory to NumberCountsArgs.

    PhotoZShiftFactory, PhotoZShiftandStretchFactory, and
    SourceGalaxySelectFieldFactory are shared (defined once in
    ``firecrown.likelihood_base``) and build systematics generically over the common
    ``SourceGalaxyArgs`` base. Their ``apply()`` only reads/replaces the ``z``,
    ``dndz``, and ``field`` fields declared on that base via
    ``dataclasses.replace``, which preserves the caller's concrete args subtype, so
    treating the result as
    ``SourceGalaxySystematic[NumberCountsArgs]`` is safe at runtime even though the
    generic is invariant. Systematics that are already NumberCountsArgs-specific
    (e.g. LinearBiasSystematic) pass through unchanged.
    """
    return cast(SourceGalaxySystematic[NumberCountsArgs], systematic)


class NumberCountsFactory(BaseModel):
    """Factory class for NumberCounts objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    _cache: dict[int, NumberCounts] = PrivateAttr()
    _global_systematics_instances: Sequence[
        SourceGalaxySystematic[NumberCountsArgs]
    ] = PrivateAttr()

    type_source: TypeSource = TypeSource.DEFAULT
    per_bin_systematics: Sequence[NumberCountsSystematicFactory] = Field(
        default_factory=list
    )
    global_systematics: Sequence[NumberCountsSystematicFactory] = Field(
        default_factory=list
    )
    include_rsd: bool = False

    def model_post_init(self, _: object, /) -> None:
        """Initialize the NumberCountsFactory."""
        self._cache: dict[int, NumberCounts] = {}
        self._global_systematics_instances = [
            _as_number_counts_systematic(nc_systematic_factory.create_global())
            for nc_systematic_factory in self.global_systematics
        ]

    def create(self, tomographic_bin: ProjectedField) -> NumberCounts:
        """Create a NumberCounts object with the given tracer name and scale.

        :param tomographic_bin: the inferred redshift distribution
        :returns: a fully initialized NumberCounts object
        """
        assert isinstance(tomographic_bin, TomographicBin)
        inferred_zdist_id = id(tomographic_bin)
        if inferred_zdist_id in self._cache:
            return self._cache[inferred_zdist_id]

        systematics: list[SourceGalaxySystematic[NumberCountsArgs]] = [
            _as_number_counts_systematic(
                systematic_factory.create(tomographic_bin.bin_name)
            )
            for systematic_factory in self.per_bin_systematics
        ]
        systematics.extend(self._global_systematics_instances)

        nc = NumberCounts.create_ready(
            tomographic_bin, systematics=systematics, has_rsd=self.include_rsd
        )
        self._cache[inferred_zdist_id] = nc

        return nc

    def create_from_metadata_only(
        self,
        sacc_tracer: str,
    ) -> NumberCounts:
        """Create an WeakLensing object with the given tracer name and scale.

        :param sacc_tracer: the name of the tracer
        :returns: a fully initialized NumberCounts object
        """
        sacc_tracer_id = hash(sacc_tracer)  # Improve this
        if sacc_tracer_id in self._cache:
            return self._cache[sacc_tracer_id]
        systematics: list[SourceGalaxySystematic[NumberCountsArgs]] = [
            _as_number_counts_systematic(systematic_factory.create(sacc_tracer))
            for systematic_factory in self.per_bin_systematics
        ]
        systematics.extend(self._global_systematics_instances)

        nc = NumberCounts(
            sacc_tracer=sacc_tracer, systematics=systematics, has_rsd=self.include_rsd
        )
        self._cache[sacc_tracer_id] = nc

        return nc
