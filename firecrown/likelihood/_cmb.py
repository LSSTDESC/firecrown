"""CMB source class and factory. Currently only supports CMB lensing convergence."""

from dataclasses import dataclass

import pyccl
import sacc
from pydantic import BaseModel, ConfigDict, PrivateAttr

from firecrown.likelihood_base import Source, Tracer
from firecrown.metadata_types import ProjectedField, CMBLensing, TypeSource
from firecrown.modeling_tools import ModelingTools


@dataclass(frozen=True)
class CMBConvergenceArgs:
    """Arguments used by a CMB convergence Source to create Firecrown tracers."""

    scale: float = 1.0
    field: str = "delta_matter"
    z_source: float = 1100.0


class CMBConvergence(Source):
    """Source for CMB lensing convergence in a two-point statistic."""

    def __init__(
        self,
        *,
        sacc_tracer: str,
        scale: float = 1.0,
        z_source: float = 1100.0,
    ):
        """Initialize the CMBConvergence object.

        :param sacc_tracer: The SACC tracer name.
        :param scale: the scale of the source.
        :param z_source: the source redshift for CMB lensing.
        """
        super().__init__(sacc_tracer)

        self.sacc_tracer = sacc_tracer
        self.scale = scale
        self.z_source = z_source
        self.current_tracer_args: None | CMBConvergenceArgs = None
        self.tracer_args: CMBConvergenceArgs

    def read_systematics(self, sacc_data: sacc.Sacc) -> None:
        """Do nothing because this Source has no systematic components."""

    def _read(self, sacc_data: sacc.Sacc) -> None:
        """Initialize projection arguments and check that the SACC tracer exists."""
        self.tracer_args = CMBConvergenceArgs(
            scale=self.scale,
            field="delta_matter",
            z_source=self.z_source,
        )

        # This path only checks the SACC tracer name; it does not read its metadata.
        sacc_data.get_tracer(self.sacc_tracer)

    def get_scale(self) -> float:
        """Return the scale for this source."""
        current_args = self.current_tracer_args
        if current_args is None:
            raise RuntimeError("current_tracer_args is not initialized")
        return current_args.scale

    def create_tracers(
        self, tools: ModelingTools
    ) -> tuple[list[Tracer], CMBConvergenceArgs]:
        """Create the Firecrown tracer that wraps the CCL lensing tracer."""
        ccl_cosmo = tools.get_ccl_cosmology()
        tracer_args = self.tracer_args

        # Create the CCL lensing tracer using z_source from tracer_args.
        ccl_cmb_tracer = pyccl.CMBLensingTracer(
            ccl_cosmo, z_source=tracer_args.z_source
        )
        tracers = [
            Tracer(
                ccl_cmb_tracer, tracer_name="cmb_convergence", field=tracer_args.field
            )
        ]

        self.current_tracer_args = tracer_args
        return tracers, tracer_args

    @classmethod
    def create_ready(
        cls, sacc_tracer: str, scale: float = 1.0, z_source: float = 1100.0
    ) -> "CMBConvergence":
        """Create a CMBConvergence object ready for use."""
        obj = cls(sacc_tracer=sacc_tracer, scale=scale, z_source=z_source)
        obj.tracer_args = CMBConvergenceArgs(
            scale=scale, field="delta_matter", z_source=z_source
        )
        return obj


class CMBConvergenceFactory(BaseModel):
    """Factory class for CMBConvergence objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    _cache: dict[int, CMBConvergence] = PrivateAttr()

    type_source: TypeSource = TypeSource.DEFAULT
    z_source: float = 1100.0
    scale: float = 1.0

    def model_post_init(self, _: object, /) -> None:
        """Initialize the CMBConvergenceFactory."""
        self._cache: dict[int, CMBConvergence] = {}

    def create(self, cmb_tracer: ProjectedField) -> CMBConvergence:
        """Create a CMBConvergence object from projected-field metadata.

        :param cmb_tracer: CMB lensing projected-field metadata.
        :returns: a fully initialized CMBConvergence object
        """
        assert isinstance(cmb_tracer, CMBLensing)
        # bin_name contains the SACC tracer name.
        sacc_tracer = cmb_tracer.bin_name
        tracer_id = hash(sacc_tracer)

        if tracer_id in self._cache:
            return self._cache[tracer_id]

        cmb_conv = CMBConvergence.create_ready(
            sacc_tracer=sacc_tracer, scale=self.scale, z_source=self.z_source
        )
        self._cache[tracer_id] = cmb_conv

        return cmb_conv

    def create_from_metadata_only(self, sacc_tracer: str) -> CMBConvergence:
        """Create a CMBConvergence object from metadata only.

        :param sacc_tracer: The SACC tracer name.
        :returns: a fully initialized CMBConvergence object
        """
        tracer_id = hash(sacc_tracer)
        if tracer_id in self._cache:
            return self._cache[tracer_id]

        cmb_conv = CMBConvergence.create_ready(
            sacc_tracer=sacc_tracer, scale=self.scale, z_source=self.z_source
        )
        self._cache[tracer_id] = cmb_conv

        return cmb_conv
