"""CMB lensing cross-correlation analysis example generator.

Generates synthetic power spectra for cosmic shear and CMB lensing convergence
from model predictions with Gaussian noise and a diagonal covariance.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Sequence

import numpy as np
import pyccl
import sacc
import typer
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from firecrown.likelihood import NamedParameters

from ...utils import upper_triangle_indices
from ..analysis import AnalysisBuilder, FrameworkCosmology, Model, Parameter

# pylint: disable=duplicate-code

CMB_TRACER_NAME = "cmb_convergence"
BUILD_LIKELIHOOD_FACTORY = "firecrown.likelihood.factories.build_two_point_likelihood"


@dataclass
class ExampleCMBCross(AnalysisBuilder):
    """CMB lensing cross-correlation analysis example with synthetic data.

    Generates synthetic shear auto- and cross-power spectra for configurable
    source-galaxy bins, plus their cross-spectra with CMB lensing convergence.
    """

    description: ClassVar[str] = (
        "Weak lensing cosmic shear cross-correlated with CMB lensing convergence"
    )

    prefix: Annotated[
        str,
        typer.Option(
            help=(
                "Prefix for generated filenames (e.g., 'cmb_cross' creates "
                "'cmb_cross.sacc')"
            ),
            show_default=True,
        ),
    ] = "cmb_cross"

    seed: Annotated[
        int,
        typer.Option(
            help="Random seed for reproducible synthetic data generation",
            show_default=True,
        ),
    ] = 42

    n_bins: Annotated[
        int,
        typer.Option(
            help="Number of galaxy tomographic redshift bins",
            show_default=True,
        ),
    ] = 2

    z_max: Annotated[
        float,
        typer.Option(
            help="Maximum redshift for n(z) distributions",
            show_default=True,
        ),
    ] = 2.0

    n_z_points: Annotated[
        int,
        typer.Option(
            help="Number of redshift points for n(z) sampling",
            show_default=True,
        ),
    ] = 600

    ell_min: Annotated[
        float,
        typer.Option(
            help="Minimum multipole for power spectrum",
            show_default=True,
        ),
    ] = 10.0

    ell_max: Annotated[
        float,
        typer.Option(
            help="Maximum multipole for power spectrum",
            show_default=True,
        ),
    ] = 1000.0

    n_ell_points: Annotated[
        int,
        typer.Option(
            help="Number of multipole points for power spectrum",
            show_default=True,
        ),
    ] = 10

    noise_level: Annotated[
        float,
        typer.Option(
            help="Relative noise level for synthetic data",
            show_default=True,
        ),
    ] = 0.01

    sigma_z: Annotated[
        float,
        typer.Option(
            help="Width of Gaussian redshift distributions",
            show_default=True,
        ),
    ] = 0.25

    z_source: Annotated[
        float,
        typer.Option(
            help="Source redshift for the CMB lensing convergence CCL tracer",
            show_default=True,
        ),
    ] = 1100.0

    include_cmb_auto: Annotated[
        bool,
        typer.Option(
            help="Include the CMB convergence auto-correlation",
            show_default=True,
        ),
    ] = True

    def _setup_phase(
        self, progress: Progress, summary: Table, _output_path: Path
    ) -> tuple[pyccl.Cosmology, np.ndarray, np.ndarray]:
        """Setup phase of SACC generation."""
        task1 = progress.add_task("Setting up cosmology and coordinates...", total=None)
        cosmo = self.cosmology_analysis_spec().to_ccl_cosmology()
        summary.add_row("[b]Cosmology[/b]", "")
        self._show_cosmology_config(cosmo, summary)

        z_range, ell_range = self._create_coordinate_arrays()
        summary.add_section()
        summary.add_row("[b]Coordinates[/b]", "")
        self._show_coordinate_config(z_range, ell_range, summary)
        progress.update(task1, completed=True)

        return cosmo, z_range, ell_range

    def _tracer_phase(
        self,
        progress: Progress,
        summary: Table,
        cosmo: pyccl.Cosmology,
        z_range: np.ndarray,
    ) -> tuple[sacc.Sacc, list[pyccl.WeakLensingTracer], pyccl.CMBLensingTracer]:
        """Create SACC tracers and CCL tracers for shear and CMB convergence."""
        task2 = progress.add_task("Creating tomographic and CMB tracers...", total=None)
        np.random.seed(self.seed)
        sacc_data = sacc.Sacc()
        bin_centers, galaxy_tracers = self._create_galaxy_tracers(
            sacc_data, cosmo, z_range
        )
        cmb_tracer = self._create_cmb_tracer(sacc_data, cosmo)

        summary.add_section()
        summary.add_row("[b]Tracers[/b]", "")
        self._show_tracer_config(bin_centers, summary)
        progress.update(task2, completed=True)

        return sacc_data, galaxy_tracers, cmb_tracer

    def _spectra_phase(
        self,
        progress: Progress,
        summary: Table,
        sacc_data: sacc.Sacc,
        cosmo: pyccl.Cosmology,
        galaxy_tracers: list[pyccl.WeakLensingTracer],
        cmb_tracer: pyccl.CMBLensingTracer,
        ell_range: np.ndarray,
    ) -> list[np.ndarray]:
        """Power spectra computation phase."""
        task3 = progress.add_task("Computing power spectra...", total=None)
        theory_cls = self._generate_power_spectra(
            sacc_data, cosmo, galaxy_tracers, cmb_tracer, ell_range
        )
        summary.add_section()
        summary.add_row("[b]Power Spectra[/b]", "")
        self._show_power_spectrum_config(summary)
        progress.update(task3, completed=True)
        return theory_cls

    def _covariance_phase(
        self,
        progress: Progress,
        summary: Table,
        sacc_data: sacc.Sacc,
        theory_cls: list[np.ndarray],
    ) -> None:
        """Covariance matrix generation phase."""
        task4 = progress.add_task("Adding covariance matrix...", total=None)
        summary.add_section()
        summary.add_row("[b]Covariance Matrix[/b]", "")
        self._show_covariance_config(summary)
        self._add_covariance_matrix(sacc_data, theory_cls)
        progress.update(task4, completed=True)

    def _save_phase(
        self, progress: Progress, sacc_data: sacc.Sacc, output_path: Path
    ) -> Path:
        """Save SACC file phase."""
        sacc_full_file = output_path / f"{self.prefix}.sacc"
        task5 = progress.add_task("Saving SACC file...", total=None)
        sacc_data.save_fits(sacc_full_file, overwrite=True)
        progress.update(task5, completed=True)
        return sacc_full_file

    def generate_sacc(self, output_path: Path) -> Path:
        """Generate synthetic CMB cross-correlation data in SACC format.

        Writes SACC tracers for the source-galaxy bins and CMB lensing convergence,
        along with synthetic power spectra and their covariance.

        :param output_path: Output directory
        :returns: Path to generated SACC file
        """
        summary = Table(
            title="CMB Lensing Cross-Correlation Example",
            border_style="blue",
            show_header=False,
        )
        summary.add_column("Parameter", style="cyan", no_wrap=True)
        summary.add_column("Value", style="green")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console,
        ) as progress:

            # Phase 1: Setup
            cosmo, z_range, ell_range = self._setup_phase(
                progress, summary, output_path
            )

            # Phase 2: SACC and CCL tracers
            sacc_data, galaxy_tracers, cmb_tracer = self._tracer_phase(
                progress, summary, cosmo, z_range
            )

            # Phase 3: Power spectra
            theory_cls = self._spectra_phase(
                progress,
                summary,
                sacc_data,
                cosmo,
                galaxy_tracers,
                cmb_tracer,
                ell_range,
            )

            # Phase 4: Covariance
            self._covariance_phase(progress, summary, sacc_data, theory_cls)

            # Phase 5: Save
            sacc_full_file = self._save_phase(progress, sacc_data, output_path)

            progress.console.print(
                f"[dim]Generated {len(theory_cls)} power spectra[/dim]"
            )

        summary.add_section()
        summary.add_row("[b]Output File[/b]", sacc_full_file.as_posix())

        self.console.print(summary)

        return sacc_full_file

    def _create_coordinate_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Create coordinate arrays for redshift and multipole sampling.

        :returns: Tuple of (z_range, ell_range) arrays for sampling
        """
        z_range = np.linspace(0, self.z_max, self.n_z_points) + 0.05
        ell_range = np.logspace(
            np.log10(self.ell_min), np.log10(self.ell_max), self.n_ell_points
        )
        return z_range, ell_range

    def _show_cosmology_config(self, cosmo: pyccl.Cosmology, table: Table) -> None:
        """Display cosmology configuration."""
        params = [
            ("Omega_c", ".3f"),
            ("Omega_b", ".3f"),
            ("h", ".2f"),
            ("Omega_k", ".3f"),
            ("T_CMB", ".2f"),
            ("Neff", ".2f"),
            ("w0", ".1f"),
            ("wa", ".1f"),
            ("A_s", ".1e"),
            ("sigma8", ".2f"),
            ("n_s", ".2f"),
        ]

        for param, fmt in params:
            if cosmo[param] is not None and not np.isnan(cosmo[param]):
                table.add_row(param, f"{cosmo[param]:{fmt}}")

    def _show_coordinate_config(
        self, z_range: np.ndarray, ell_range: np.ndarray, table: Table
    ) -> None:
        """Display coordinate configuration."""
        table.add_row("Redshift", f"{z_range.min():.2f} - {z_range.max():.2f}")
        table.add_row("Multipoles", f"{ell_range.min():.0f} - {ell_range.max():.0f}")

    def _show_tracer_config(self, bin_centers: np.ndarray, table: Table) -> None:
        """Display the source-galaxy bin and CMB lensing configuration."""
        table.add_row("Number of galaxy bins", f"{self.n_bins}")
        table.add_row("Redshift width", f"{self.sigma_z:.2f}")
        table.add_row("Random seed", f"{self.seed}")
        table.add_row("Bin centers", ", ".join(f"{x:.3f}" for x in bin_centers))
        table.add_row("CMB source redshift", f"{self.z_source:.1f}")

    def _show_power_spectrum_config(self, table: Table) -> None:
        """Display power spectrum configuration."""
        n_galaxy_correlations = self.n_bins * (self.n_bins + 1) // 2
        n_cmb_cross = self.n_bins
        n_cmb_auto = 1 if self.include_cmb_auto else 0

        table.add_row("Galaxy correlations", f"{n_galaxy_correlations} (auto + cross)")
        table.add_row("CMB-galaxy cross-correlations", f"{n_cmb_cross}")
        table.add_row("CMB auto-correlation", f"{n_cmb_auto}")
        table.add_row("Noise level", f"{self.noise_level:.3f}")

    def _show_covariance_config(self, table: Table) -> None:
        """Display covariance configuration."""
        n_galaxy = self.n_ell_points * self.n_bins * (self.n_bins + 1) // 2
        n_cmb_cross = self.n_ell_points * self.n_bins
        n_cmb_auto = self.n_ell_points if self.include_cmb_auto else 0

        table.add_row("Number of points", f"{n_galaxy + n_cmb_cross + n_cmb_auto}")
        table.add_row("Format", "diagonal")

    def _create_galaxy_tracers(
        self, sacc_data: sacc.Sacc, cosmo: pyccl.Cosmology, z_range: np.ndarray
    ) -> tuple[np.ndarray, list[pyccl.WeakLensingTracer]]:
        """Create a SACC tracer and a CCL weak-lensing tracer for each bin.

        :param sacc_data: SACC data object to populate with SACC tracers
        :param cosmo: CCL cosmology for the weak-lensing projections
        :param z_range: Redshift sampling array
        :returns: Bin centers and CCL WeakLensingTracer objects
        """
        tracers = []
        bin_centers = np.linspace(0.2, self.z_max * 0.8, self.n_bins)

        for i, z_mean in enumerate(bin_centers):
            nz = np.exp(-0.5 * (z_range - z_mean) ** 2 / self.sigma_z**2)

            tracer_name = f"trc{i}"
            sacc_data.add_tracer("NZ", tracer_name, z_range, nz)

            tracers.append(pyccl.WeakLensingTracer(cosmo, dndz=(z_range, nz)))

        return bin_centers, tracers

    def _create_cmb_tracer(
        self, sacc_data: sacc.Sacc, cosmo: pyccl.Cosmology
    ) -> pyccl.CMBLensingTracer:
        """Create the CMB lensing convergence CCL tracer.

        The CMB observable is represented in the SACC file by a ``MapTracer``
        (spin-0, unit beam), with its source redshift stored in metadata under
        the ``z_lss`` key.

        :param sacc_data: SACC data object to populate with SACC tracer metadata
        :param cosmo: CCL cosmology object for CCL-tracer calculations
        :returns: CCL CMBLensingTracer object for theory calculations
        """
        beam_ells = np.array([0.0, self.ell_max])
        sacc_data.add_tracer(
            "Map",
            CMB_TRACER_NAME,
            0,
            beam_ells,
            np.ones_like(beam_ells),
            metadata={"z_lss": self.z_source},
        )
        return pyccl.CMBLensingTracer(cosmo, z_source=self.z_source)

    def _generate_power_spectra(
        self,
        sacc_data: sacc.Sacc,
        cosmo: pyccl.Cosmology,
        galaxy_tracers: list[pyccl.WeakLensingTracer],
        cmb_tracer: pyccl.CMBLensingTracer,
        ell_range: np.ndarray,
    ) -> list[np.ndarray]:
        """Generate synthetic shear and CMB convergence power spectra.

        Compute theoretical C_ell for all shear bin pairs, all convergence-shear
        pairs, and optionally the convergence auto-spectrum. Add independent
        Gaussian noise scaled by the predictions and store the noisy values in SACC.

        :param sacc_data: SACC data object to populate with synthetic observations
        :param cosmo: CCL cosmology for theoretical predictions
        :param galaxy_tracers: CCL tracers for the galaxy tomographic bins
        :param cmb_tracer: CMB lensing convergence CCL tracer
        :param ell_range: Multipole sampling array
        :returns: List of noise-free theoretical power spectra for covariance
        """
        theory_cls = []

        def add_noisy_cl(
            data_type: str, tracer1: str, tracer2: str, cl_theory: np.ndarray
        ) -> None:
            noise = np.random.normal(size=len(cl_theory)) * self.noise_level * cl_theory
            cl_noisy = cl_theory + noise
            sacc_data.add_ell_cl(data_type, tracer1, tracer2, ell_range, cl_noisy)
            theory_cls.append(cl_theory)

        # Galaxy-galaxy auto and cross-correlations.
        for i, j in upper_triangle_indices(len(galaxy_tracers)):
            cl_theory = pyccl.angular_cl(
                cosmo, galaxy_tracers[i], galaxy_tracers[j], ell_range
            )
            add_noisy_cl("galaxy_shear_cl_ee", f"trc{i}", f"trc{j}", cl_theory)

        # CMB-galaxy cross-correlations.
        for i, galaxy_tracer in enumerate(galaxy_tracers):
            cl_theory = pyccl.angular_cl(cosmo, cmb_tracer, galaxy_tracer, ell_range)
            add_noisy_cl(
                "cmbGalaxy_convergenceShear_cl_e",
                CMB_TRACER_NAME,
                f"trc{i}",
                cl_theory,
            )

        # CMB auto-correlation.
        if self.include_cmb_auto:
            cl_theory = pyccl.angular_cl(cosmo, cmb_tracer, cmb_tracer, ell_range)
            add_noisy_cl(
                "cmb_convergence_cl", CMB_TRACER_NAME, CMB_TRACER_NAME, cl_theory
            )

        return theory_cls

    def _add_covariance_matrix(
        self, sacc_data: sacc.Sacc, theory_cls: list[np.ndarray]
    ) -> None:
        """Add diagonal covariance matrix based on theoretical predictions.

        :param sacc_data: SACC data object to populate with covariance
        :param theory_cls: Theoretical power spectra for uncertainty estimation
        """
        all_theory = np.concatenate(theory_cls)
        cov_diag = (self.noise_level * all_theory) ** 2
        covariance = np.diag(cov_diag)
        sacc_data.add_covariance(covariance)

    def generate_factory(self, output_path: Path, _sacc: Path) -> str:
        """Write the YAML configuration and identify the likelihood factory.

        The likelihood factory uses ``TwoPointFactory`` to build statistics from
        the SACC measurements. ``WeakLensingFactory`` and
        ``CMBConvergenceFactory`` build the corresponding Sources from projected
        field metadata extracted from the SACC tracers.

        :param output_path: Output directory
        :param _sacc: SACC file path
        :returns: Fully qualified name of the likelihood factory function
        """
        output_file = output_path / f"{self.prefix}_experiment.yaml"
        output_file.write_text(self._get_yaml_config(_sacc))
        return BUILD_LIKELIHOOD_FACTORY

    def _get_yaml_config(self, sacc_path: Path) -> str:
        """Generate the YAML likelihood configuration content.

        :param sacc_path: SACC file path
        :returns: YAML configuration as a string
        """
        sacc_path_str = self.get_sacc_file(sacc_path)
        return f"""---

data_source:
  sacc_data_file: {sacc_path_str}

two_point_factory:
  correlation_space: harmonic
  weak_lensing_factories:
    - type_source: default
      global_systematics: []
      per_bin_systematics:
        - type: PhotoZShiftFactory
  cmb_factories:
    - type_source: default
      z_source: {self.z_source}

ccl_factory:
  require_nonlinear_pk: true
"""

    def get_build_parameters(self, sacc_path: Path) -> NamedParameters:
        """Return the likelihood configuration path for likelihood construction."""
        experiment_path = sacc_path.parent / f"{self.prefix}_experiment.yaml"
        return NamedParameters(
            {
                "likelihood_config": (
                    experiment_path.absolute().as_posix()
                    if self.use_absolute_path
                    else experiment_path.name
                )
            }
        )

    def get_models(self) -> list[Model]:
        """Define photo-z shift parameters for each tomographic bin.

        :returns: Model with delta_z parameters for all galaxy bins
        """
        parameters: list[tuple[str, str, float, float, float, bool]] = [
            (
                f"trc{bin_index}_delta_z",
                rf"\delta_{{z{bin_index}}}",
                -5.0,
                5.0,
                0.5,
                True,
            )
            for bin_index in range(self.n_bins)
        ]
        return [
            Model(
                name=f"firecrown_{self.prefix}",
                description="Model parameters for CMB cross-correlation analysis",
                parameters=[Parameter.from_tuple(*param) for param in parameters],
            )
        ]

    def required_cosmology(self) -> FrameworkCosmology:
        """Return cosmology requirement level."""
        return FrameworkCosmology.NONLINEAR

    def required_distance_max_z(self) -> float:
        """Return a redshift past the CMB lensing source redshift.

        The background/distance splines must reach at least z_source for the
        CMB lensing tracer to be usable.
        """
        return self.z_source * 1.1

    def get_options_desc(self) -> Sequence[tuple[str, str]]:
        """Return description of CMB Cross-Correlation options."""
        return [
            ("Number of Galaxy Bins", f"{self.n_bins}"),
            ("Include CMB Auto-Correlation", f"{self.include_cmb_auto}"),
            ("CMB Source Redshift", f"{self.z_source}"),
            ("Noise Level", f"{self.noise_level}"),
            ("Redshift Width", f"{self.sigma_z}"),
            ("Redshift Max", f"{self.z_max}"),
            ("Ell Min", f"{self.ell_min}"),
            ("Ell Max", f"{self.ell_max}"),
            ("Number of Ell Points", f"{self.n_ell_points}"),
            ("Number of Z Points", f"{self.n_z_points}"),
        ]
