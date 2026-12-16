"""Number counts source and systematics."""

from firecrown.likelihood.number_counts._factories import (
    ConstantMagnificationBiasSystematicFactory,
    LinearBiasSystematicFactory,
    MagnificationBiasSystematicFactory,
    NumberCountsFactory,
    NumberCountsSystematicFactory,
    PTNonLinearBiasSystematicFactory,
    SpecZStretchFactory,
)
from firecrown.likelihood.number_counts._source import NumberCounts
from firecrown.likelihood.number_counts._systematics import (
    ConstantMagnificationBiasSystematic,
    FoGKernel,
    LinearBiasSystematic,
    MagnificationBiasSystematic,
    PhotoZShift,
    PhotoZShiftandStretch,
    PTNonLinearBiasSystematic,
    SelectField,
    SpecZStretch,
    dndz_stretch_fog_gaussian,
    dndz_stretch_fog_lorentzian,
)

# Re-export shared factories from base module
from firecrown.likelihood_base import (
    PhotoZShiftandStretchFactory,
    PhotoZShiftFactory,
    SourceGalaxySelectFieldFactory,
)

__all__ = [
    # Sources and systematics
    "ConstantMagnificationBiasSystematic",
    "FoGKernel",
    "LinearBiasSystematic",
    "MagnificationBiasSystematic",
    "NumberCounts",
    "PhotoZShift",
    "PhotoZShiftandStretch",
    "PTNonLinearBiasSystematic",
    "SelectField",
    "SpecZStretch",
    "dndz_stretch_fog_gaussian",
    "dndz_stretch_fog_lorentzian",
    # Factories
    "ConstantMagnificationBiasSystematicFactory",
    "LinearBiasSystematicFactory",
    "MagnificationBiasSystematicFactory",
    "NumberCountsFactory",
    "NumberCountsSystematicFactory",
    "PhotoZShiftandStretchFactory",
    "PhotoZShiftFactory",
    "PTNonLinearBiasSystematicFactory",
    "SourceGalaxySelectFieldFactory",
    "SpecZStretchFactory",
]
