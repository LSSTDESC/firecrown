"""Supernova SRD analysis example generator.

Generates a supernova analysis example using synthetic LSST DESC SRD Year 1 data.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar

import typer

from firecrown.likelihood import NamedParameters

from ..analysis import (
    CCL_COSMOLOGY_MINIMAL_SET,
    COSMO_DESC,
    AnalysisBuilder,
    CCLCosmologySpec,
    FrameworkCosmology,
    Model,
    Parameter,
    PriorGaussian,
    copy_template,
    download_from_url,
)
from . import _sn_srd_template


def sn_srd_magnitude_parameter() -> Parameter:
    """Return the supernova absolute magnitude parameter of the SRD sample.

    :returns: Free parameter sn_ddf_sample_M with a Gaussian prior
    """
    return Parameter(
        name="sn_ddf_sample_M",
        symbol=r"\mathcal{M}",
        lower_bound=-20.0,
        upper_bound=-19.0,
        default_value=-19.3,
        free=True,
        prior=PriorGaussian(mean=-19.4, sigma=0.05),
    )


@dataclass
class ExampleSupernovaSRD(AnalysisBuilder):
    """Supernova SRD analysis example.

    Downloads the synthetic LSST DESC SRD Year 1 supernova data and generates
    framework configurations for apparent-magnitude fitting.
    """

    description: ClassVar[str] = "Supernova SRD analysis with LSST DESC synthetic data"

    data_url: ClassVar[str] = (
        "https://github.com/LSSTDESC/"
        "firecrown/releases/download/files-v1.0.0/srd-y1.sacc"
    )

    prefix: Annotated[
        str,
        typer.Option(
            help=(
                "Prefix for generated filenames (e.g., 'sn_srd' creates 'sn_srd.sacc')"
            ),
            show_default=True,
        ),
    ] = "sn_srd"

    def generate_sacc(self, output_path: Path) -> Path:
        """Download synthetic supernova SRD data from LSST DESC.

        :param output_path: Output directory
        :returns: Path to downloaded SACC file
        """
        sacc_full_file = output_path / f"{self.prefix}.sacc"
        download_from_url(
            self.data_url, sacc_full_file, self.console, "Downloading SN SRD data..."
        )
        return sacc_full_file

    def generate_factory(self, output_path: Path, _sacc: Path) -> Path:
        """Copy supernova factory template.

        :param output_path: Output directory
        :param _sacc: SACC file path (unused)
        :returns: Path to factory file
        """
        output_file = output_path / f"{self.prefix}_factory.py"
        copy_template(_sn_srd_template, output_file)
        return output_file

    def get_build_parameters(self, sacc_path: Path) -> NamedParameters:
        """Return SACC file path for likelihood construction.

        :returns: Named parameters with sacc_file path
        """
        return NamedParameters({"sacc_file": self.get_sacc_file(sacc_path)})

    def get_models(self) -> list[Model]:
        """Define supernova absolute magnitude parameter.

        :returns: Single model with M parameter
        """
        return [
            Model(
                name=f"firecrown_{self.prefix}",
                description="Model for SN SRD example",
                parameters=[sn_srd_magnitude_parameter()],
            )
        ]

    def required_cosmology(self) -> FrameworkCosmology:
        """Return cosmology requirement level."""
        return FrameworkCosmology.BACKGROUND

    def cosmology_analysis_spec(self) -> CCLCosmologySpec:
        """Return the cosmology analysis specification.

        :returns: The cosmology analysis specification
        """
        parameter_names = CCL_COSMOLOGY_MINIMAL_SET + ["A_s"]
        parameters = [COSMO_DESC[param_name] for param_name in parameter_names]
        return CCLCosmologySpec(parameters=parameters)
