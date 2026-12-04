"""The DES Y1 3x2pt likelihood factory module."""

import os

import firecrown.likelihood.number_counts as nc
import firecrown.likelihood.weak_lensing as wl
from firecrown.likelihood import ConstGaussian, NamedParameters, TwoPoint
from firecrown.likelihood.factories import load_sacc_data
from firecrown.modeling_tools import CCLFactory, ModelingTools


def build_likelihood(params: NamedParameters) -> tuple[ConstGaussian, ModelingTools]:
    """Build the DES Y1 3x2pt likelihood and its modeling tools.

    Each ``TwoPoint`` statistic supplies a data vector from SACC and computes
    the corresponding theory vector using the Firecrown ``Tracer`` objects
    produced by its ``Source`` objects.
    """
    # Share one linear intrinsic alignment model across all weak-lensing Sources.
    # The empty string leaves the shared parameters without a bin-specific prefix;
    # passing this object to each Source is what makes it apply to all bins.
    lai_systematic = wl.LinearAlignmentSystematic(sacc_tracer="")

    # Associate each weak-lensing Source with a SACC tracer name (src0 through src3)
    # so it can be reused across two-point statistics.
    sources: dict[str, wl.WeakLensing | nc.NumberCounts] = {}

    for i in range(4):
        # Give each source-galaxy bin its own shear calibration parameter.
        mbias = wl.MultiplicativeShearBias(sacc_tracer=f"src{i}")

        # Model photo-z bias by shifting each bin's inferred redshift distribution
        # with a separate parameter prefixed by its SACC tracer name.
        wl_pzshift = wl.PhotoZShift(sacc_tracer=f"src{i}")

        sources[f"src{i}"] = wl.WeakLensing(
            sacc_tracer=f"src{i}", systematics=[lai_systematic, mbias, wl_pzshift]
        )

    # Create number-counts Sources for the five lens-sample SACC tracer names.
    for i in range(5):
        # We also include a photo-z shift for the dndz.
        nc_pzshift = nc.PhotoZShift(sacc_tracer=f"lens{i}")

        # The source is created and saved (temporarily in the sources dict).
        sources[f"lens{i}"] = nc.NumberCounts(
            sacc_tracer=f"lens{i}", systematics=[nc_pzshift], derived_scale=True
        )

    # Build a TwoPoint statistic for each shear SACC data type and bin pair.
    stats = {}
    for stat, sacc_stat in [
        ("xip", "galaxy_shear_xi_plus"),
        ("xim", "galaxy_shear_xi_minus"),
    ]:
        # Creating all auto/cross-correlations two-point function objects for the
        # weak-lensing probes.
        for i in range(4):
            for j in range(i, 4):
                stats[f"{stat}_src{i}_src{j}"] = TwoPoint(
                    source0=sources[f"src{i}"],
                    source1=sources[f"src{j}"],
                    sacc_data_type=sacc_stat,
                )
    # Build the statistics for shear-density cross-correlations.
    for j in range(5):
        for i in range(4):
            stats[f"gammat_lens{j}_src{i}"] = TwoPoint(
                source0=sources[f"src{i}"],
                source1=sources[f"lens{j}"],
                sacc_data_type="galaxy_shearDensity_xi_t",
            )

    # Build the galaxy-density autocorrelation statistic for each lens bin.
    for i in range(5):
        stats[f"wtheta_lens{i}_lens{i}"] = TwoPoint(
            source0=sources[f"lens{i}"],
            source1=sources[f"lens{i}"],
            sacc_data_type="galaxy_density_xi",
        )

    # The statistic order determines the order of both likelihood vectors.
    likelihood = ConstGaussian(statistics=list(stats.values()))

    # We load the correct SACC file.
    sacc_file = params.get_string("sacc_file")
    # Translate environment variables, if needed.
    sacc_file = os.path.expandvars(sacc_file)
    sacc_data = load_sacc_data(sacc_file)

    # Read the selected measurements and covariance, and load the SACC calibration
    # for each Source.
    likelihood.read(sacc_data)

    modeling_tools = ModelingTools(ccl_factory=CCLFactory(require_nonlinear_pk=True))

    # The connector calls this factory and receives both objects.
    return likelihood, modeling_tools
