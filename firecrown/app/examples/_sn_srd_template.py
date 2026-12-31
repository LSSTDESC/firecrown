"""Supernova SRD likelihood factory for Firecrown analysis.

The factory builds a Gaussian likelihood for supernova apparent magnitudes
supplied in a SACC file.
"""

from pathlib import Path

import firecrown.likelihood.supernova as sn
from firecrown.likelihood import ConstGaussian, NamedParameters
from firecrown.likelihood.factories import load_sacc_data
from firecrown.modeling_tools import (
    CCLFactory,
    ModelingTools,
    PoweSpecAmplitudeParameter,
)


def build_likelihood(params: NamedParameters) -> tuple[ConstGaussian, ModelingTools]:
    """Build a supernova SRD likelihood.

    The ``Supernova`` statistic reads the supplied apparent magnitudes and
    predicts the corresponding magnitudes using the cosmological distance
    modulus and a shared absolute-magnitude parameter.

    Required parameters:

    - sacc_file: Path to SACC data file

    :param params: Named parameters containing configuration
    :returns: Configured ConstGaussian likelihood and ModelingTools
    :raises ValueError: If required parameters are missing
    :raises FileNotFoundError: If SACC file does not exist
    """
    # Validate required configuration parameters
    assert "sacc_file" in params, "sacc_file must be provided in the configuration"

    sacc_file = Path(params.get_string("sacc_file"))

    # Create supernova statistic
    stat = sn.Supernova(sacc_tracer="sn_ddf_sample")

    # Build the Gaussian likelihood from the supernova statistic.
    likelihood = ConstGaussian(statistics=[stat])

    # Validate and load SACC data file
    assert sacc_file.exists(), f"SACC file not found: {sacc_file}"
    sacc_data = load_sacc_data(sacc_file)

    # The statistic reads the apparent magnitudes and redshifts for the named
    # SACC tracer, and the likelihood loads the corresponding covariance.
    likelihood.read(sacc_data)

    # Create modeling tools with CCL factory for cosmological calculations
    # - CCLFactory provides cosmological calculations via Core Cosmology Library
    # - require_nonlinear_pk=False for supernova analysis
    # - amplitude_parameter=AS for supernova analysis (sigma8 would require the linear
    #   power spectrum)
    modeling_tools = ModelingTools(
        ccl_factory=CCLFactory(
            require_nonlinear_pk=False,
            amplitude_parameter=PoweSpecAmplitudeParameter.AS,
        )
    )

    # Return likelihood and modeling tools for parameter estimation
    # - likelihood: Configured ConstGaussian likelihood with SACC data
    # - modeling_tools: CCL-based tools for cosmological computations
    # Compatible with CosmoSIS, Cobaya and NumCosmo
    return likelihood, modeling_tools
