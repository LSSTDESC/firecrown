"""
Tests for the module firecrown.likelihood.statistic.source.
"""

# pylint: disable=too-many-locals

import itertools as it
from types import ModuleType
from typing import Callable, List, Sequence

import numpy as np
import numpy.typing as npt
import pyccl
import pytest
import sacc
from numpy.testing import assert_allclose
from pydantic import ValidationError
from scipy.interpolate import Akima1DInterpolator
from scipy.stats import exponnorm, laplace
from scipy.stats import norm as normal

import firecrown.likelihood.number_counts as nc
import firecrown.likelihood.number_counts._factories as nc_factories
import firecrown.likelihood.number_counts._systematics as nc_sys
import firecrown.likelihood.weak_lensing as wl
from firecrown.likelihood._source import (
    SourceGalaxy,
    SourceGalaxyArgs,
    SourceGalaxySelectField,
    Tracer,
    dndz_shift_and_stretch_active,
    dndz_shift_and_stretch_passive,
)
from firecrown.likelihood.number_counts import (
    FoGKernel,
    dndz_convolve_fog_gaussian,
    dndz_convolve_fog_lorentzian,
)
from firecrown.likelihood.number_counts._args import NumberCountsArgs
from firecrown.likelihood.weak_lensing import WeakLensingArgs
from firecrown.metadata_functions import extract_all_tracers_tomographic_bins
from firecrown.modeling_tools import ModelingTools
from firecrown.updatable import ParamsMap, get_default_params
from firecrown.utils import base_model_from_yaml, base_model_to_yaml
from tests._types import SaccGalaxyHarmonicFixture


@pytest.fixture(
    name="nc_sys_factory",
    params=[
        nc_factories.PhotoZShiftFactory(),
        nc_factories.PhotoZShiftandStretchFactory(),
        nc_factories.LinearBiasSystematicFactory(),
        nc_factories.PTNonLinearBiasSystematicFactory(),
        nc_factories.MagnificationBiasSystematicFactory(),
        nc_factories.ConstantMagnificationBiasSystematicFactory(),
        nc_factories.SpecZFoGFactory(),
        nc_factories.SpecZFoGFactory(kernel=FoGKernel.LORENTZIAN),
    ],
    ids=[
        "PhotoZShiftFactory",
        "PhotoZShiftandStretchFactory",
        "LinearBiasSystematicFactory",
        "PTNonLinearBiasSystematicFactory",
        "MagnificationBiasSystematicFactory",
        "ConstantMagnificationBiasSystematicFactory",
        "SpecZFoGFactory_gaussian",
        "SpecZFoGFactory_lorentzian",
    ],
)
def fixture_nc_sys_factory(
    request: pytest.FixtureRequest,
) -> nc_factories.NumberCountsSystematicFactory:
    """Fixture for the NumberCountsSystematicFactory class."""
    return request.param


@pytest.fixture(
    name="wl_sys_factory",
    params=[
        wl.LinearAlignmentSystematicFactory(),
        wl.MultiplicativeShearBiasFactory(),
        wl.TattAlignmentSystematicFactory(include_z_dependence=True),
        wl.TattAlignmentSystematicFactory(include_z_dependence=False),
        wl.TattAlignmentSystematicFactory(
            include_z_dependence=True, ia_a_d_is_bta=True
        ),
        wl.PhotoZShiftFactory(),
        wl.PhotoZShiftandStretchFactory(),
    ],
    ids=[
        "LinearAlignmentSystematicFactory",
        "MultiplicativeShearBiasFactory",
        "TattAlignmentSystematicFactory_z",
        "TattAlignmentSystematicFactory",
        "TattAlignmentSystematicFactory_z_bta",
        "PhotoZShiftFactory",
        "PhotoZShiftandStretchFactory",
    ],
)
def fixture_wl_sys_factory(
    request: pytest.FixtureRequest,
) -> wl.WeakLensingSystematicFactory:
    """Fixture for the WeakLensingSystematicFactory class."""
    return request.param


class TrivialSourceGalaxyArgs(SourceGalaxyArgs):
    """This is the most trivial possible subclass of SourceGalaxyArgs."""


class TrivialSourceGalaxy(SourceGalaxy[TrivialSourceGalaxyArgs]):
    """This is the most trivial possible subclass of SourceGalaxy."""

    def create_tracers(self, tools: ModelingTools) -> tuple[Sequence[Tracer], object]:
        raise NotImplementedError(
            "TrivialSourceGalaxy only supports source argument tests."
        )

    def get_scale(self) -> float:
        return 1.0


def test_trivial_tracer_construction(empty_pyccl_tracer: pyccl.Tracer) -> None:
    trivial = Tracer(empty_pyccl_tracer)
    assert trivial.ccl_tracer is empty_pyccl_tracer
    # If we have not assigned a name through the initializer, the name of the resulting
    # Tracer object is the class name of the :class:`pyccl.Tracer` that was used to
    # create it.
    assert trivial.tracer_name == "Tracer"
    # If we have not supplied a field, and have not supplied a tracer_name, then the
    # field is "delta_matter".
    assert trivial.field == "delta_matter"
    assert trivial.pt_tracer is None
    assert not trivial.has_pt


def test_tracer_construction_with_name(empty_pyccl_tracer: pyccl.Tracer) -> None:
    named = Tracer(empty_pyccl_tracer, tracer_name="Fred")
    assert named.ccl_tracer is empty_pyccl_tracer
    assert named.tracer_name == "Fred"
    assert named.field == "Fred"
    assert named.pt_tracer is None
    assert not named.has_pt


def test_nc_linear_bias_systematic() -> None:
    a = nc_sys.LinearBiasSystematic("xxx")
    assert isinstance(a, nc_sys.LinearBiasSystematic)
    assert a.parameter_prefix == "xxx"
    assert a.alphag is None
    assert a.alphaz is None
    assert a.z_piv is None
    assert not a.is_updated()

    a.update(ParamsMap({"xxx_alphag": 1.0, "xxx_alphaz": 2.0, "xxx_z_piv": 1.5}))
    assert a.is_updated()
    assert a.alphag == 1.0
    assert a.alphaz == 2.0
    assert a.z_piv == 1.5

    a.reset()
    assert not a.is_updated()
    assert a.parameter_prefix == "xxx"
    assert a.alphag is None
    assert a.alphaz is None
    assert a.z_piv is None


def test_nc_nonlinear_bias_systematic_tracer_args_missing(
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    a = nc_sys.LinearBiasSystematic("xxx")
    # The values in the ParamsMap and the tracer_args are set to allow easy verification
    # that a tracer_args of None is handled correctly.
    a.update(ParamsMap({"xxx_alphag": 1.0, "xxx_alphaz": 1.0, "xxx_z_piv": 0.0}))
    tracer_args = NumberCountsArgs(z=np.array([0.0]), dndz=np.array([1.0]))
    new_tracer_args = a.apply(tools_with_vanilla_cosmology, tracer_args)
    assert new_tracer_args.bias is not None
    assert np.allclose(new_tracer_args.bias, np.array([1.0]))


def test_trivial_source_galaxy_construction() -> None:
    trivial = TrivialSourceGalaxy(sacc_tracer="no-sacc-tracer")

    with pytest.raises(
        RuntimeError,
        match="Must initialize tracer_args before calling _read on SourceGalaxy",
    ):
        trivial.read(sacc.Sacc())


def test_trivial_source_select_field() -> None:
    tools = ModelingTools()
    trivial = TrivialSourceGalaxy(sacc_tracer="no-sacc-tracer")
    select_field: SourceGalaxySelectField[SourceGalaxyArgs] = SourceGalaxySelectField(
        "new_field"
    )
    trivial.tracer_args = TrivialSourceGalaxyArgs(
        z=np.array([1.0]), dndz=np.array([1.0]), field="old_field"
    )

    new_args = select_field.apply(tools, trivial.tracer_args)
    assert new_args.field == "new_field"
    assert trivial.tracer_args.field == "old_field"


def test_weak_lensing_source_init(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data
    expected_distribution = sacc_galaxy_cells_src0_src0.distributions["src0"]

    source = wl.WeakLensing(sacc_tracer="src0")
    source.read(sacc_data)

    assert_allclose(source.tracer_args.z, expected_distribution.z)
    assert_allclose(source.tracer_args.dndz, expected_distribution.dndz)
    source.update(ParamsMap())
    ts = source.get_tracers(tools_with_vanilla_cosmology)
    assert len(ts) == 1
    dp = source.get_derived_parameters()
    assert dp is not None
    assert len(dp) == 0


def test_weak_lensing_source_create_ready(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    src0 = next((obj for obj in all_tracers if obj.bin_name == "src0"), None)
    assert src0 is not None

    source_ready = wl.WeakLensing.create_ready(tomographic_bin=src0)

    source_read = wl.WeakLensing(sacc_tracer="src0")
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)


def test_weak_lensing_source_factory(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    src0 = next((obj for obj in all_tracers if obj.bin_name == "src0"), None)
    assert src0 is not None

    wl_factory = wl.WeakLensingFactory(per_bin_systematics=[], global_systematics=[])
    source_ready = wl_factory.create(tomographic_bin=src0)

    source_read = wl.WeakLensing(sacc_tracer="src0")
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)


def test_weak_lensing_source_factory_cache(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    src0 = next((obj for obj in all_tracers if obj.bin_name == "src0"), None)
    assert src0 is not None

    wl_factory = wl.WeakLensingFactory(per_bin_systematics=[], global_systematics=[])
    source_ready = wl_factory.create(tomographic_bin=src0)

    assert source_ready is wl_factory.create(tomographic_bin=src0)


@pytest.mark.parametrize("include_z_dependence", [True, False])
def test_weak_lensing_source_factory_global_systematics(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
    include_z_dependence: bool,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    src0 = next((obj for obj in all_tracers if obj.bin_name == "src0"), None)
    assert src0 is not None

    global_systematics: List[
        wl.LinearAlignmentSystematicFactory | wl.TattAlignmentSystematicFactory
    ] = [
        wl.LinearAlignmentSystematicFactory(),
        wl.TattAlignmentSystematicFactory(include_z_dependence=include_z_dependence),
    ]
    wl_factory = wl.WeakLensingFactory(
        per_bin_systematics=[], global_systematics=global_systematics
    )
    source_ready = wl_factory.create(tomographic_bin=src0)

    # pylint: disable=protected-access
    source_read = wl.WeakLensing(
        sacc_tracer="src0", systematics=wl_factory._global_systematics_instances
    )
    # pylint: enable=protected-access
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)
    assert source_ready.systematics == source_read.systematics


def test_weak_lensing_source_init_wrong_name(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_src0_src0.sacc_data

    source = wl.WeakLensing(sacc_tracer="src10")
    with pytest.raises(KeyError, match="src10"):
        source.read(sacc_data)


def test_number_counts_source_init(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:

    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data
    expected_distribution = sacc_galaxy_cells_lens0_lens0.distributions["lens0"]

    source = nc.NumberCounts(sacc_tracer="lens0")
    source.read(sacc_data)

    assert_allclose(source.tracer_args.z, expected_distribution.z)
    assert_allclose(source.tracer_args.dndz, expected_distribution.dndz)
    source.update(ParamsMap(lens0_bias=1.1))
    dp = source.get_derived_parameters()
    assert dp is not None
    assert len(dp) == 0
    ts = source.get_tracers(tools_with_vanilla_cosmology)
    assert len(ts) == 1


def test_number_counts_source_create_ready(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    lens0 = next((obj for obj in all_tracers if obj.bin_name == "lens0"), None)
    assert lens0 is not None

    source_ready = nc.NumberCounts.create_ready(tomographic_bin=lens0)

    source_read = nc.NumberCounts(sacc_tracer="lens0")
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)


def test_number_counts_source_factory(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    lens0 = next((obj for obj in all_tracers if obj.bin_name == "lens0"), None)
    assert lens0 is not None

    nc_factory = nc.NumberCountsFactory(per_bin_systematics=[], global_systematics=[])
    source_ready = nc_factory.create(tomographic_bin=lens0)

    source_read = nc.NumberCounts(sacc_tracer="lens0")
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)


def test_number_counts_source_factory_cache(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    lens0 = next((obj for obj in all_tracers if obj.bin_name == "lens0"), None)
    assert lens0 is not None

    nc_factory = nc.NumberCountsFactory(per_bin_systematics=[], global_systematics=[])
    source_ready = nc_factory.create(tomographic_bin=lens0)

    assert source_ready is nc_factory.create(tomographic_bin=lens0)


def test_number_counts_source_factory_global_systematics(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data

    all_tracers = extract_all_tracers_tomographic_bins(sacc_data)
    lens0 = next((obj for obj in all_tracers if obj.bin_name == "lens0"), None)
    assert lens0 is not None

    global_systematics = [nc_factories.PTNonLinearBiasSystematicFactory()]
    nc_factory = nc.NumberCountsFactory(
        per_bin_systematics=[],
        global_systematics=global_systematics,
    )
    source_ready = nc_factory.create(tomographic_bin=lens0)

    # pylint: disable=protected-access
    source_read = nc.NumberCounts(
        sacc_tracer="lens0", systematics=nc_factory._global_systematics_instances
    )
    # pylint: enable=protected-access
    source_read.read(sacc_data)

    assert_allclose(source_ready.tracer_args.z, source_read.tracer_args.z)
    assert_allclose(source_ready.tracer_args.dndz, source_read.tracer_args.dndz)
    assert source_ready.systematics == source_read.systematics


def test_number_counts_source_init_wrong_name(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
) -> None:
    sacc_data = sacc_galaxy_cells_lens0_lens0.sacc_data

    source = nc.NumberCounts(sacc_tracer="lens10")
    with pytest.raises(KeyError, match="lens10"):
        source.read(sacc_data)


def test_number_counts_systematic_factory(
    nc_sys_factory: nc_factories.NumberCountsSystematicFactory,
) -> None:
    sys_pz_shift = nc_sys_factory.create("bin_1")
    assert sys_pz_shift.parameter_prefix == "bin_1"


def test_wl_photozshiftfactory_no_globals() -> None:
    factory = wl.PhotoZShiftFactory()
    with pytest.raises(ValueError, match="PhotoZShift cannot be global"):
        _ = factory.create_global()


def test_wl_photozshiftandstretchfactory_no_globals() -> None:
    factory = wl.PhotoZShiftandStretchFactory()
    with pytest.raises(ValueError, match="PhotoZShiftandStretch cannot be global"):
        _ = factory.create_global()


def test_wl_multiplicativeshearbiasfactory_no_globals() -> None:
    factory = wl.MultiplicativeShearBiasFactory()
    with pytest.raises(ValueError, match="MultiplicativeShearBias cannot be global"):
        _ = factory.create_global()


def test_nc_photozshiftfactory_no_globals() -> None:
    factory = nc_factories.PhotoZShiftFactory()
    with pytest.raises(ValueError, match="PhotoZShift cannot be global"):
        _ = factory.create_global()


def test_nc_photozshiftandstretchfactory_no_globals() -> None:
    factory = nc_factories.PhotoZShiftandStretchFactory()
    with pytest.raises(ValueError, match="PhotoZShiftandStretch cannot be global"):
        _ = factory.create_global()


@pytest.mark.parametrize("module", [wl, nc], ids=["weak_lensing", "number_counts"])
def test_selectfieldfactory_no_per_bin(module: ModuleType) -> None:
    factory = module.SourceGalaxySelectFieldFactory(field_name="new_field")
    with pytest.raises(ValueError, match="SourceGalaxySelectField cannot be per-bin"):
        _ = factory.create("bin_1")


def test_selectfieldfactory_requires_field_name() -> None:
    with pytest.raises(ValidationError, match="field_name"):
        _ = wl.WeakLensingFactory.model_validate(
            {"global_systematics": [{"type": "SourceGalaxySelectFieldFactory"}]}
        )


def test_wl_selectfieldfactory_sets_tracer_field(
    sacc_galaxy_cells_src0_src0: SaccGalaxyHarmonicFixture,
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    (src0,) = extract_all_tracers_tomographic_bins(
        sacc_galaxy_cells_src0_src0.sacc_data
    )
    factory = wl.WeakLensingFactory.model_validate(
        {
            "global_systematics": [
                {
                    "type": "SourceGalaxySelectFieldFactory",
                    "field_name": "delta_matter_baryons",
                }
            ]
        }
    )
    source = factory.create(src0)
    source.update(ParamsMap())

    tracers = source.get_tracers(tools_with_vanilla_cosmology)
    assert [tracer.field for tracer in tracers] == ["delta_matter_baryons"]


def test_nc_selectfieldfactory_sets_tracer_field(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    (lens0,) = extract_all_tracers_tomographic_bins(
        sacc_galaxy_cells_lens0_lens0.sacc_data
    )
    factory = nc.NumberCountsFactory.model_validate(
        {
            "global_systematics": [
                {
                    "type": "SourceGalaxySelectFieldFactory",
                    "field_name": "delta_matter_baryons",
                }
            ]
        }
    )
    source = factory.create(lens0)
    source.update(ParamsMap({"lens0_bias": 1.5}))

    tracers = source.get_tracers(tools_with_vanilla_cosmology)
    assert [tracer.field for tracer in tracers] == ["delta_matter_baryons"]


def test_nc_speczfogfactory_no_globals() -> None:
    """Check that the systematic cannot be created for all bins at once."""
    factory = nc_factories.SpecZFoGFactory()
    with pytest.raises(ValueError, match="SpecZFoG cannot be global"):
        _ = factory.create_global()


def test_nc_speczfogfactory_unknown_kernel() -> None:
    """Check that the factory rejects a kernel that is not in FoGKernel."""
    with pytest.raises(ValidationError, match="kernel"):
        _ = nc.NumberCountsFactory.model_validate(
            {"per_bin_systematics": [{"type": "SpecZFoGFactory", "kernel": "top"}]}
        )


def test_nc_linearbiassystematicfactory_no_globals() -> None:
    factory = nc_factories.LinearBiasSystematicFactory()
    with pytest.raises(ValueError, match="LinearBiasSystematic cannot be global"):
        _ = factory.create_global()


def test_nc_magnificationbiassystematicfactory_no_globals() -> None:
    factory = nc_factories.MagnificationBiasSystematicFactory()
    with pytest.raises(
        ValueError, match="MagnificationBiasSystematic cannot be global"
    ):
        _ = factory.create_global()


def test_nc_constantmagnificationbiassystematicfactory_no_globals() -> None:
    factory = nc_factories.ConstantMagnificationBiasSystematicFactory()
    with pytest.raises(
        ValueError, match="ConstantMagnificationBiasSystematic cannot be global"
    ):
        _ = factory.create_global()


def test_weak_lensing_systematic_factory(
    wl_sys_factory: wl.WeakLensingSystematicFactory,
) -> None:
    sys_pz_shift = wl_sys_factory.create("bin_1")
    assert sys_pz_shift.parameter_prefix == "bin_1"


def test_wl_photozshiftandstretch_systematic(
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    a = wl.PhotoZShiftandStretch("xxx")
    assert isinstance(a, wl.PhotoZShiftandStretch)
    assert a.parameter_prefix == "xxx"
    assert a.delta_z is None
    assert a.sigma_z is None
    assert not a.is_updated()

    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": 1.0}))
    assert a.is_updated()
    assert a.delta_z == 0.0
    assert a.sigma_z == 1.0

    a.reset()
    assert not a.is_updated()
    assert a.parameter_prefix == "xxx"
    assert a.delta_z is None
    assert a.sigma_z is None

    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": -1.0}))
    assert a.is_updated()
    tracer_args = WeakLensingArgs(z=np.array([0.0, 0.1]), dndz=np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="Stretch Parameter must be positive"):
        _ = a.apply(tools_with_vanilla_cosmology, tracer_args)

    a.reset()
    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": 1.0}))
    new_tracer_args = a.apply(tools_with_vanilla_cosmology, tracer_args)
    assert new_tracer_args.dndz is not None
    assert_allclose(new_tracer_args.z, tracer_args.z)
    assert_allclose(new_tracer_args.dndz, tracer_args.dndz)


def test_nc_photozshiftandstretch_systematic(
    tools_with_vanilla_cosmology: ModelingTools,
) -> None:
    a = nc_sys.PhotoZShiftandStretch("xxx")
    assert isinstance(a, nc_sys.PhotoZShiftandStretch)
    assert a.parameter_prefix == "xxx"
    assert a.delta_z is None
    assert a.sigma_z is None
    assert not a.is_updated()

    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": 1.0}))
    assert a.is_updated()
    assert a.delta_z == 0.0
    assert a.sigma_z == 1.0

    a.reset()
    assert not a.is_updated()
    assert a.parameter_prefix == "xxx"
    assert a.delta_z is None
    assert a.sigma_z is None

    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": -1.0}))
    assert a.is_updated()
    tracer_args = NumberCountsArgs(z=np.array([0.0, 0.1]), dndz=np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="Stretch Parameter must be positive"):
        _ = a.apply(tools_with_vanilla_cosmology, tracer_args)

    a.reset()
    a.update(ParamsMap({"xxx_delta_z": 0.0, "xxx_sigma_z": 1.0}))
    new_tracer_args = a.apply(tools_with_vanilla_cosmology, tracer_args)
    assert new_tracer_args.dndz is not None
    assert_allclose(new_tracer_args.z, tracer_args.z)
    assert_allclose(new_tracer_args.dndz, tracer_args.dndz)


@pytest.mark.parametrize(
    "shift,stretch,transform",
    it.product(
        [0.0, 0.1, -0.1],
        [1.0, 0.9, 1.1],
        [dndz_shift_and_stretch_active, dndz_shift_and_stretch_passive],
    ),
)
def test_dndz_shift_active(
    shift: float,
    stretch: float,
    transform: Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.float64], float, float],
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ],
) -> None:
    sigma = 0.05
    mu = 0.5
    shift = 0.1
    stretch = 1.0

    z_array = np.linspace(0.2, 1.2, 20_000, dtype=np.float64)
    dndz_array = (
        np.exp(-0.5 * (z_array - mu) ** 2 / sigma**2) / sigma / np.sqrt(2.0 * np.pi)
    )

    dndz_shifted_stretched = (
        np.exp(-0.5 * (z_array - mu + shift) ** 2 / (stretch * sigma) ** 2)
        / sigma
        / stretch
        / np.sqrt(2.0 * np.pi)
    )

    z_new, dndz_new = transform(z_array, dndz_array, shift, stretch)

    dndz_interp = Akima1DInterpolator(z_new, dndz_new, method="makima")
    dndz_interp_vals = np.nan_to_num(dndz_interp(z_array))

    assert_allclose(dndz_interp_vals, dndz_shifted_stretched, rtol=1.0e-6, atol=1.0e-6)


def test_dndz_shift_and_stretch_active_negative_sigma() -> None:
    with pytest.raises(ValueError, match="Stretch Parameter must be positive"):
        dndz_shift_and_stretch_active(
            z=np.array([0.0, 0.1]),
            dndz=np.array([1.0, 1.0]),
            delta_z=0.0,
            sigma_z=-1.0,
        )


def test_dndz_shift_and_stretch_passive_negative_sigma() -> None:
    with pytest.raises(ValueError, match="Stretch Parameter must be positive"):
        dndz_shift_and_stretch_passive(
            z=np.array([0.0, 0.1]),
            dndz=np.array([1.0, 1.0]),
            delta_z=0.0,
            sigma_z=-1.0,
        )


@pytest.mark.parametrize("shift,active", it.product([0.0, 0.1, -0.1], [True, False]))
def test_photoz_shift(
    tools_with_vanilla_cosmology: ModelingTools, shift: float, active: bool
) -> None:
    photoz_shift = nc_sys.PhotoZShift("John", active=active)
    photoz_shift.update(ParamsMap({"John_delta_z": shift}))
    sigma = 0.05
    mu = 0.5

    z_array = np.linspace(0.2, 1.2, 20_000, dtype=np.float64)
    dndz_array = (
        np.exp(-0.5 * (z_array - mu) ** 2 / sigma**2) / sigma / np.sqrt(2.0 * np.pi)
    )
    tracer_args = NumberCountsArgs(z=z_array, dndz=dndz_array)
    mod_tracer_args = photoz_shift.apply(tools_with_vanilla_cosmology, tracer_args)

    if active:
        mod_z, mod_dndz = dndz_shift_and_stretch_active(z_array, dndz_array, shift, 1.0)
    else:
        mod_z, mod_dndz = dndz_shift_and_stretch_passive(
            z_array, dndz_array, shift, 1.0
        )

    assert_allclose(mod_z, mod_tracer_args.z)
    assert_allclose(mod_dndz, mod_tracer_args.dndz)


@pytest.mark.parametrize(
    "shift,stretch,active", it.product([0.0, 0.1, -0.1], [1.0, 0.9, 1.1], [True, False])
)
def test_photoz_shift_stretch(
    tools_with_vanilla_cosmology: ModelingTools,
    shift: float,
    stretch: float,
    active: bool,
) -> None:
    photoz_shift_stretch = nc_sys.PhotoZShiftandStretch("John", active=active)
    photoz_shift_stretch.update(
        ParamsMap({"John_delta_z": shift, "John_sigma_z": stretch})
    )
    sigma = 0.05
    mu = 0.5

    z_array = np.linspace(0.2, 1.2, 20_000, dtype=np.float64)
    dndz_array = (
        np.exp(-0.5 * (z_array - mu) ** 2 / sigma**2) / sigma / np.sqrt(2.0 * np.pi)
    )
    tracer_args = NumberCountsArgs(z=z_array, dndz=dndz_array)
    mod_tracer_args = photoz_shift_stretch.apply(
        tools_with_vanilla_cosmology, tracer_args
    )

    if active:
        mod_z, mod_dndz = dndz_shift_and_stretch_active(
            z_array, dndz_array, shift, stretch
        )
    else:
        mod_z, mod_dndz = dndz_shift_and_stretch_passive(
            z_array, dndz_array, shift, stretch
        )

    assert_allclose(mod_z, mod_tracer_args.z)
    assert_allclose(mod_dndz, mod_tracer_args.dndz)


FOG_Z_MEAN = 0.5
FOG_WIDTH = 0.03

FogTransform = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64], float],
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
]


def _gaussian_dndz(z: npt.NDArray[np.float64], width: float) -> npt.NDArray[np.float64]:
    """Compute a normalized Gaussian dndz centered on FOG_Z_MEAN."""
    x = (z - FOG_Z_MEAN) / width
    return np.exp(-0.5 * x**2) / (np.sqrt(2.0 * np.pi) * width)


def _fog_gaussian_exact(
    z: npt.NDArray[np.float64], sigma_s: float
) -> npt.NDArray[np.float64]:
    """Compute the Gaussian dndz convolved with the Gaussian kernel."""
    return _gaussian_dndz(z, np.hypot(FOG_WIDTH, sigma_s))


def _fog_lorentzian_exact(
    z: npt.NDArray[np.float64], sigma_s: float
) -> npt.NDArray[np.float64]:
    """Compute the Gaussian dndz convolved with the exponential kernel."""
    shape = sigma_s / (np.sqrt(2.0) * FOG_WIDTH)
    x = z - FOG_Z_MEAN
    return 0.5 * (
        exponnorm.pdf(x, shape, scale=FOG_WIDTH)
        + exponnorm.pdf(-x, shape, scale=FOG_WIDTH)
    )


FOG_TRANSFORMS = pytest.mark.parametrize(
    "transform,exact",
    [
        (dndz_convolve_fog_gaussian, _fog_gaussian_exact),
        (dndz_convolve_fog_lorentzian, _fog_lorentzian_exact),
    ],
    ids=["gaussian", "lorentzian"],
)


@FOG_TRANSFORMS
@pytest.mark.parametrize("sigma_v", [300.0, 3000.0])
@pytest.mark.parametrize("amplitude", [1.0, 10.0])
@pytest.mark.parametrize(
    "z",
    [
        np.linspace(0.2, 0.8, 1000),
        np.linspace(0.2, 0.8, 1001),
        np.geomspace(0.2, 0.8, 1000),
    ],
    ids=["even", "odd", "logarithmic"],
)
def test_dndz_convolve_fog(
    transform: FogTransform,
    exact: Callable[[npt.NDArray[np.float64], float], npt.NDArray[np.float64]],
    sigma_v: float,
    amplitude: float,
    z: npt.NDArray[np.float64],
) -> None:
    """Compare with the exact convolution, for any grid and normalization."""
    sigma_s = (1.0 + FOG_Z_MEAN) * sigma_v / 299792.458
    z_new, dndz_new = transform(z, amplitude * _gaussian_dndz(z, FOG_WIDTH), sigma_v)

    assert_allclose(z_new, z)
    expected = amplitude * exact(z, sigma_s)
    assert_allclose(dndz_new, expected, rtol=0.0, atol=1.0e-4 * expected.max())


@FOG_TRANSFORMS
def test_dndz_convolve_fog_coarse_grid(
    transform: FogTransform,
    exact: Callable[[npt.NDArray[np.float64], float], npt.NDArray[np.float64]],
) -> None:
    """Check the change of the dndz when sigma_s is smaller than the grid step."""
    z = np.linspace(0.0, 1.0, 100)
    sigma_v = 300.0
    sigma_s = (1.0 + FOG_Z_MEAN) * sigma_v / 299792.458
    assert sigma_s < 0.2 * (z[1] - z[0])

    dndz = _gaussian_dndz(z, FOG_WIDTH)
    _, dndz_new = transform(z, dndz, sigma_v)

    def variance(values: npt.NDArray[np.float64]) -> float:
        return np.average((z - np.average(z, weights=values)) ** 2, weights=values)

    added_variance = variance(dndz_new) - variance(dndz)
    expected = variance(exact(z, sigma_s)) - variance(dndz)
    assert_allclose(added_variance, expected, rtol=0.15)


@FOG_TRANSFORMS
def test_dndz_convolve_fog_limits(transform: FogTransform, exact: object) -> None:
    """Check that a negligible velocity dispersion leaves the dndz unchanged."""
    del exact
    z = np.linspace(0.2, 0.8, 100)
    dndz = _gaussian_dndz(z, FOG_WIDTH)

    z_new, dndz_new = transform(z, dndz, 0.0)
    assert_allclose(z_new, z)
    assert_allclose(dndz_new, dndz)

    # Below 1e-6 of the grid step the dndz is returned unchanged.
    _, dndz_new = transform(z, dndz, 1.0e-6)
    assert_allclose(dndz_new, dndz, rtol=0.0)


@FOG_TRANSFORMS
@pytest.mark.parametrize("sigma_v", [-1.0, np.nan, np.inf])
def test_dndz_convolve_fog_invalid_sigma_v(
    transform: FogTransform, exact: object, sigma_v: float
) -> None:
    """Check that a negative or non-finite velocity dispersion raises an error."""
    del exact
    z = np.linspace(0.2, 0.8, 100)
    with pytest.raises(ValueError, match="sigma_v must be finite and not negative"):
        transform(z, _gaussian_dndz(z, FOG_WIDTH), sigma_v)


@FOG_TRANSFORMS
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_dndz_convolve_fog_invalid_dndz(
    transform: FogTransform, exact: object, value: float
) -> None:
    """Check that a dndz that cannot be normalized raises an error."""
    del exact
    z = np.linspace(0.2, 0.8, 100)
    with pytest.raises(ValueError, match="integral of dndz must be positive"):
        transform(z, np.full_like(z, value), 300.0)


@pytest.mark.parametrize(
    "transform,cdf",
    [
        (dndz_convolve_fog_gaussian, normal.cdf),
        (dndz_convolve_fog_lorentzian, laplace(scale=np.sqrt(0.5)).cdf),
    ],
    ids=["gaussian", "lorentzian"],
)
@pytest.mark.parametrize("width", [0.01, 0.1])
@pytest.mark.parametrize("sigma_v", [300.0, 1000.0, 3000.0])
def test_dndz_convolve_fog_top_hat(
    transform: FogTransform,
    cdf: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    width: float,
    sigma_v: float,
) -> None:
    """Compare with the exact convolution of a top-hat inside a wider grid.

    The convolved dndz and its derivative with respect to sigma_v are checked, also
    for a kernel wider than the top-hat.
    """
    z = np.linspace(0.35, 0.65, 3001)
    half_step = 0.5 * (z[1] - z[0])
    inside = np.abs(z - FOG_Z_MEAN) < 0.5 * width + 0.1 * half_step
    dndz = np.where(inside, 1.0 / width, 0.0)
    # The interpolated dndz falls to zero over one grid step outside the top-hat.
    lower, upper = z[inside][0] - half_step, z[inside][-1] + half_step

    def exact(sigma: float) -> npt.NDArray[np.float64]:
        sigma_s = (1.0 + FOG_Z_MEAN) * sigma / 299792.458
        return (cdf((z - lower) / sigma_s) - cdf((z - upper) / sigma_s)) / width

    _, dndz_new = transform(z, dndz, sigma_v)
    expected = exact(sigma_v)
    assert_allclose(dndz_new, expected, rtol=0.0, atol=1.0e-3 * expected.max())

    delta = 1.0e-3 * sigma_v
    derivative = transform(z, dndz, sigma_v + delta)[1] - dndz_new
    expected = exact(sigma_v + delta) - expected
    atol = 0.05 * np.abs(expected).max()
    assert_allclose(derivative, expected, rtol=0.0, atol=atol)


@pytest.mark.parametrize(
    "kernel,transform",
    [
        (FoGKernel.GAUSSIAN, dndz_convolve_fog_gaussian),
        (FoGKernel.LORENTZIAN, dndz_convolve_fog_lorentzian),
    ],
)
def test_nc_speczfog_systematic(
    tools_with_vanilla_cosmology: ModelingTools,
    kernel: FoGKernel,
    transform: FogTransform,
) -> None:
    """Check that the systematic applies its kernel to the tracer arguments."""
    systematic = nc_factories.SpecZFoGFactory(kernel=kernel).create("lens0")
    assert isinstance(systematic, nc.SpecZFoG)
    assert get_default_params(systematic) == {"lens0_sigma_v": 0.0}

    z = np.linspace(0.2, 0.8, 100)
    tracer_args = NumberCountsArgs(z=z, dndz=_gaussian_dndz(z, FOG_WIDTH))
    systematic.update(ParamsMap({"lens0_sigma_v": 3000.0}))
    new_tracer_args = systematic.apply(tools_with_vanilla_cosmology, tracer_args)

    expected_z, expected_dndz = transform(z, tracer_args.dndz, 3000.0)
    assert_allclose(new_tracer_args.z, expected_z)
    assert_allclose(new_tracer_args.dndz, expected_dndz)


@pytest.mark.parametrize(
    "kernel,transform",
    [
        ("gaussian", dndz_convolve_fog_gaussian),
        ("lorentzian", dndz_convolve_fog_lorentzian),
    ],
)
def test_nc_speczfog_from_yaml(
    sacc_galaxy_cells_lens0_lens0: SaccGalaxyHarmonicFixture,
    tools_with_vanilla_cosmology: ModelingTools,
    kernel: str,
    transform: FogTransform,
) -> None:
    """Check the C_ells of a source with RSD and FoG created from YAML."""
    factory = base_model_from_yaml(
        nc.NumberCountsFactory,
        f"""
        per_bin_systematics:
        - type: SpecZFoGFactory
          kernel: {kernel}
        include_rsd: true
        """,
    )
    assert (
        base_model_from_yaml(
            nc.NumberCountsFactory, base_model_to_yaml(factory)
        ).model_dump()
        == factory.model_dump()
    )

    (lens0,) = extract_all_tracers_tomographic_bins(
        sacc_galaxy_cells_lens0_lens0.sacc_data
    )
    source = factory.create(lens0)
    source.update(ParamsMap({"lens0_bias": 1.5, "lens0_sigma_v": 3000.0}))
    (tracer,) = source.get_tracers(tools_with_vanilla_cosmology)
    assert tracer.tracer_name == "galaxies+rsd"

    cosmo = tools_with_vanilla_cosmology.get_ccl_cosmology()
    ells = np.array([10.0, 100.0, 1000.0])

    def compute_cells(dndz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        expected = pyccl.NumberCountsTracer(
            cosmo,
            has_rsd=True,
            dndz=(lens0.z, dndz),
            bias=(lens0.z, np.full_like(lens0.z, 1.5)),
        )
        return pyccl.angular_cl(cosmo, expected, expected, ells)

    cells = pyccl.angular_cl(cosmo, tracer.ccl_tracer, tracer.ccl_tracer, ells)
    _, dndz_fog = transform(lens0.z, lens0.dndz, 3000.0)
    assert_allclose(cells, compute_cells(dndz_fog), rtol=1.0e-10)
    assert np.all(cells < 0.99 * compute_cells(lens0.dndz))


def test_nc_speczfog_unknown_kernel() -> None:
    """Check that the systematic rejects a kernel that is not in FoGKernel."""
    with pytest.raises(ValueError, match="'top' is not a valid FoGKernel"):
        _ = nc.SpecZFoG("lens0", kernel="top")  # type: ignore[arg-type]


def _check_tatt_alignment_systematic_zdep(
    sys: wl.TattAlignmentSystematic, include_z_dependence: bool, ia_a_d_is_bta: bool
) -> None:
    """Check that the TattAlignmentSystematic has the expected z-dependence
    parameters: none without z-dependence, and none for the density-dependent
    term in the b_TA parameterization.
    """
    default_params = get_default_params(sys)
    for term in ["1", "2", "d"]:
        sampled = include_z_dependence and not (term == "d" and ia_a_d_is_bta)
        for param in [f"ia_zpiv_{term}", f"ia_alphaz_{term}"]:
            assert (param in default_params) == sampled


@pytest.mark.parametrize("ia_a_d_is_bta", [False, True])
@pytest.mark.parametrize("include_z_dependence", [True, False])
def test_tatt_alignment_systematics(
    include_z_dependence: bool, ia_a_d_is_bta: bool
) -> None:
    sys = wl.TattAlignmentSystematic(
        include_z_dependence=include_z_dependence, ia_a_d_is_bta=ia_a_d_is_bta
    )
    assert isinstance(sys, wl.TattAlignmentSystematic)
    _check_tatt_alignment_systematic_zdep(sys, include_z_dependence, ia_a_d_is_bta)


@pytest.mark.parametrize("ia_a_d_is_bta", [False, True])
@pytest.mark.parametrize("include_z_dependence", [True, False])
def test_tatt_alignment_systematic_factory(
    include_z_dependence: bool, ia_a_d_is_bta: bool
) -> None:
    factory = wl.TattAlignmentSystematicFactory(
        include_z_dependence=include_z_dependence, ia_a_d_is_bta=ia_a_d_is_bta
    )
    sys = factory.create_global()
    assert isinstance(sys, wl.TattAlignmentSystematic)
    _check_tatt_alignment_systematic_zdep(sys, include_z_dependence, ia_a_d_is_bta)
