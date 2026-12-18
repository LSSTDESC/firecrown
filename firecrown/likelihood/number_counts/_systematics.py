"""Systematic classes for number counts sources."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import replace
from enum import StrEnum, auto
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyccl
from pydantic_core import core_schema
from scipy.interpolate import Akima1DInterpolator

from firecrown.likelihood.number_counts._args import NumberCountsArgs
from firecrown.likelihood_base import (
    SourceGalaxyPhotoZShift,
    SourceGalaxyPhotoZShiftandStretch,
    SourceGalaxySelectField,
    SourceGalaxySystematic,
)
from firecrown.modeling_tools import ModelingTools
from firecrown.updatable import register_new_updatable_parameter


class NumberCountsSystematic(SourceGalaxySystematic[NumberCountsArgs]):
    """Abstract base class for systematics for Number Counts sources.

    Derived classes must implement :meth:`apply` with the correct signature.
    """

    @abstractmethod
    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply method to include systematics in the tracer_arg.

        This does not modify the supplied tracer_arg; it returns a new
        one that has been updated.

        :param tools: the Modeling tools used to update the tracer_arg
        :param tracer_arg: the original NumberCountsArgs to which to apply the
             systematic
        :returns: the updated NumberCountsArgs
        """


class PhotoZShift(SourceGalaxyPhotoZShift[NumberCountsArgs]):
    """Photo-z shift systematic."""


class PhotoZShiftandStretch(SourceGalaxyPhotoZShiftandStretch[NumberCountsArgs]):
    """Photo-z shift systematic."""


class SelectField(SourceGalaxySelectField[NumberCountsArgs]):
    """Systematic to select 3D field."""


SPEC_Z_FOG_DEFAULT_SIGMA_V = 0.0


class FoGKernel(StrEnum):
    """This class defines the kernel of the Fingers-of-God convolution.

    The GAUSSIAN kernel is described in :func:`dndz_convolve_fog_gaussian` and the
    LORENTZIAN kernel in :func:`dndz_convolve_fog_lorentzian`.
    """

    GAUSSIAN = auto()
    LORENTZIAN = auto()

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source_type: Any, _handler: Any
    ) -> core_schema.CoreSchema:
        """Get the Pydantic core schema for the FoGKernel class."""
        return core_schema.no_info_before_validator_function(
            lambda v: cls(v) if isinstance(v, str) else v,
            core_schema.enum_schema(cls, list(cls), sub_type="str"),
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )


def _convolve_dndz_fog(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    sigma_v: float,
    kernel: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convolve a redshift distribution with a velocity dispersion kernel.

    The convolution integral is a sum over offsets up to 10 standard deviations of
    the kernel, in steps of 0.05 standard deviations. Each term is the kernel at the
    center of the step times the average of dndz over the step, so the steps can be
    wider than the features of dndz. The averages are exact integrals of the "makima"
    interpolation of dndz, for any redshift grid. Outside the grid, dndz is zero.

    The dndz is returned unchanged when the standard deviation of the kernel is below
    1e-6 of the smallest grid step, where rounding errors dominate the averages.

    :param z: the redshifts, in increasing order
    :param dndz: the dndz, with any normalization
    :param sigma_v: the velocity dispersion in km/s
    :param kernel: the kernel as a function of the offset in standard deviations, with
        any normalization
    :returns: the redshifts and the convolved dndz
    :raises ValueError: if sigma_v is negative or not finite, or if the integral of
        dndz is not positive and finite
    """
    if not np.isfinite(sigma_v) or sigma_v < 0.0:
        raise ValueError(
            f"The velocity dispersion sigma_v must be finite and not negative, "
            f"got {sigma_v}"
        )
    norm = np.trapezoid(dndz, z)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(
            f"The integral of dndz must be positive and finite, got {norm}"
        )

    z_mean = np.trapezoid(z * dndz, z) / norm
    sigma_s = (1.0 + z_mean) * sigma_v / (pyccl.physical_constants.CLIGHT * 1.0e-3)
    if sigma_s < 1.0e-6 * np.min(np.diff(z)):
        return z, dndz

    step = 0.05
    offsets: npt.NDArray[np.float64] = np.arange(-200, 201, dtype=np.float64)
    weights = kernel(step * offsets)
    weights /= np.sum(weights)

    edges = step * (np.arange(-200, 202) - 0.5)
    dndz_integral = Akima1DInterpolator(z, dndz, method="makima").antiderivative()
    cumulative = dndz_integral(np.clip(z[:, np.newaxis] - sigma_s * edges, z[0], z[-1]))
    dndz_new = -np.diff(cumulative, axis=1) @ weights / (step * sigma_s)

    return z, np.clip(dndz_new, 0.0, None)


def dndz_convolve_fog_gaussian(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    sigma_v: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Apply the Fingers-of-God effect with a Gaussian kernel.

    The redshift distribution is convolved with

    .. math::

        K(\Delta z) = \frac{1}{\sqrt{2\pi}\,\sigma_s}
        \exp\left(-\frac{\Delta z^2}{2\sigma_s^2}\right),

    where :math:`\sigma_s = (1 + \bar{z}) \sigma_v / c` is the redshift dispersion and
    :math:`\bar{z}` is the mean redshift of the distribution. This is
    the Gaussian model of `arXiv:2008.08706 <https://arxiv.org/abs/2008.08706>`_.

    The redshift array is preserved. The part of the distribution that the convolution
    moves outside the redshift array is lost.

    :param z: the redshifts, in increasing order
    :param dndz: the dndz, with any normalization
    :param sigma_v: the velocity dispersion within the redshift bin in km/s
    :returns: the redshifts and the convolved dndz
    :raises ValueError: if sigma_v is negative or not finite, or if the integral of
        dndz is not positive and finite
    """
    return _convolve_dndz_fog(z, dndz, sigma_v, lambda x: np.exp(-0.5 * x**2))


def dndz_convolve_fog_lorentzian(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    sigma_v: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Apply the Fingers-of-God effect with a Lorentzian damping.

    The redshift distribution is convolved with

    .. math::

        K(\Delta z) = \frac{1}{\sqrt{2}\,\sigma_s}
        \exp\left(-\frac{\sqrt{2}\,|\Delta z|}{\sigma_s}\right),

    where :math:`\sigma_s = (1 + \bar{z}) \sigma_v / c` is the redshift dispersion and
    :math:`\bar{z}` is the mean redshift of the distribution. This is
    the Lorentzian model of `arXiv:2008.08706 <https://arxiv.org/abs/2008.08706>`_. The
    kernel is exponential in redshift and its Fourier transform is a Lorentzian.

    The redshift array is preserved. The part of the distribution that the convolution
    moves outside the redshift array is lost.

    :param z: the redshifts, in increasing order
    :param dndz: the dndz, with any normalization
    :param sigma_v: the velocity dispersion within the redshift bin in km/s
    :returns: the redshifts and the convolved dndz
    :raises ValueError: if sigma_v is negative or not finite, or if the integral of
        dndz is not positive and finite
    """
    return _convolve_dndz_fog(
        z, dndz, sigma_v, lambda x: np.exp(-np.sqrt(2.0) * np.abs(x))
    )


class SpecZFoG(NumberCountsSystematic):
    """A spec-z convolution for the Fingers-of-God (FoG) effect.

    This systematic convolves the spec-z distribution with a kernel to model
    the FoG effect.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar sigma_v: the velocity dispersion within the redshift bin in km/s.
    """

    def __init__(
        self, sacc_tracer: str, kernel: FoGKernel = FoGKernel.GAUSSIAN
    ) -> None:
        """Create a SpecZFoG object, using the specified tracer name.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        :param kernel: the kernel of the convolution. A value that is not in
            FoGKernel raises a ValueError.
        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.sigma_v: float = cast(
            float,
            register_new_updatable_parameter(default_value=SPEC_Z_FOG_DEFAULT_SIGMA_V),
        )

        self._transform = {
            FoGKernel.GAUSSIAN: dndz_convolve_fog_gaussian,
            FoGKernel.LORENTZIAN: dndz_convolve_fog_lorentzian,
        }[FoGKernel(kernel)]

    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply a convolution to the spec-z distribution of a source.

        :param tools: currently unused, but required by interface
        :param tracer_arg: the original NumberCountsArgs to which to apply the
            systematic
        :returns: a new NumberCountsArgs with the systematic applied
        """
        new_z, new_dndz = self._transform(tracer_arg.z, tracer_arg.dndz, self.sigma_v)
        return replace(tracer_arg, z=new_z, dndz=new_dndz)


LINEAR_BIAS_DEFAULT_ALPHAZ = 0.0
LINEAR_BIAS_DEFAULT_ALPHAG = 0.0
LINEAR_BIAS_DEFAULT_Z_PIV = 0.5


class LinearBiasSystematic(NumberCountsSystematic):
    """Linear bias systematic.

    This systematic adds a linear bias model which varies with redshift and
    the growth function.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar alphaz: the redshift exponent of the bias.
    :ivar alphag: the growth function exponent of the bias.
    :ivar z_piv: the pivot redshift of the bias.
    """

    def __init__(self, sacc_tracer: str):
        """Initialize the LinearBiasSystematic.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.

        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.alphaz: float = cast(
            float,
            register_new_updatable_parameter(default_value=LINEAR_BIAS_DEFAULT_ALPHAZ),
        )
        self.alphag: float = cast(
            float,
            register_new_updatable_parameter(default_value=LINEAR_BIAS_DEFAULT_ALPHAG),
        )
        self.z_piv: float = cast(
            float,
            register_new_updatable_parameter(default_value=LINEAR_BIAS_DEFAULT_Z_PIV),
        )

    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply a linear bias systematic.

        :param tools: the ModelingTools used to update the tracer_arg
        :param tracer_arg: a NumberCountsArgs object with values to be updated

        :returns: the updated NumberCountsArgs object
        """
        ccl_cosmo = tools.get_ccl_cosmology()
        pref = ((1.0 + tracer_arg.z) / (1.0 + self.z_piv)) ** self.alphaz
        pref *= (
            pyccl.growth_factor(ccl_cosmo, 1.0 / (1.0 + tracer_arg.z)) ** self.alphag
        )

        if tracer_arg.bias is None:
            bias = np.ones_like(tracer_arg.z, dtype=np.float64)
        else:
            bias = tracer_arg.bias
        bias = bias * pref

        return replace(
            tracer_arg,
            bias=bias,
        )


PT_NON_LINEAR_BIAS_DEFAULT_B_2 = 1.0
PT_NON_LINEAR_BIAS_DEFAULT_B_S = 1.0


class PTNonLinearBiasSystematic(NumberCountsSystematic):
    """Non-linear bias systematic.

    This systematic adds a linear bias model which varies with redshift and
    the growth function.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar b_2: the quadratic bias.
    :ivar b_s: the stochastic bias.
    """

    def __init__(self, sacc_tracer: None | str = None):
        """Initialize the PTNonLinearBiasSystematic.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.

        """
        super().__init__(parameter_prefix=sacc_tracer)
        self.b_2: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=PT_NON_LINEAR_BIAS_DEFAULT_B_2
            ),
        )
        self.b_s: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=PT_NON_LINEAR_BIAS_DEFAULT_B_S
            ),
        )

    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply a non-linear bias systematic.

        :param tools: currently unused, but required by interface
        :param tracer_arg: a NumberCountsArgs object with values to be updated

        :returns: the updated NumberCountsArgs object
        """
        z = tracer_arg.z
        b_2_z = self.b_2 * np.ones_like(z, dtype=np.float64)
        b_s_z = self.b_s * np.ones_like(z, dtype=np.float64)
        # b_1 uses the "bias" field
        return replace(
            tracer_arg,
            has_pt=True,
            b_2=(z, b_2_z),
            b_s=(z, b_s_z),
        )


class MagnificationBiasSystematic(NumberCountsSystematic):
    """Magnification bias systematic.

    This systematic adds a magnification bias model for galaxy number contrast
    following Joachimi & Bridle (2010), arXiv:0911.2454.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar r_lim: the limiting magnitude.
    :ivar sig_c: the intrinsic dispersion of the source redshift distribution.
    :ivar eta: the slope of the luminosity function.
    :ivar z_c: the characteristic redshift of the source distribution.
    :ivar z_m: the slope of the source redshift distribution.
    """

    def __init__(self, sacc_tracer: str):
        """Initialize the MagnificationBiasSystematic.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.r_lim: float = cast(
            float, register_new_updatable_parameter(default_value=24.0)
        )
        self.sig_c: float = cast(
            float, register_new_updatable_parameter(default_value=9.83)
        )
        self.eta: float = cast(
            float, register_new_updatable_parameter(default_value=19.0)
        )
        self.z_c: float = cast(
            float, register_new_updatable_parameter(default_value=0.39)
        )
        self.z_m: float = cast(
            float, register_new_updatable_parameter(default_value=0.055)
        )

    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply a magnification bias systematic.

        :param tools: currently unused, but required by the interface
        :param tracer_arg: a NumberCountsArgs object with values to be updated

        :returns: an updated NumberCountsArgs object
        """
        z_bar = self.z_c + self.z_m * (self.r_lim - 24.0)
        # The slope of log(n_tot(z,r_lim)) with respect to r_lim
        # where n_tot(z,r_lim) is the luminosity function after using fit (C.1)
        s = (
            self.eta / self.r_lim
            - 3.0 * self.z_m / z_bar
            + 1.5 * self.z_m * np.power(tracer_arg.z / z_bar, 1.5) / z_bar
        )

        if tracer_arg.mag_bias is None:
            mag_bias = np.ones_like(tracer_arg.z, dtype=np.float64)
        else:
            mag_bias = tracer_arg.mag_bias[1]
        mag_bias = mag_bias * s / np.log(10)

        return replace(
            tracer_arg,
            mag_bias=(tracer_arg.z, mag_bias),
        )


CONSTANT_MAGNIFICATION_BIAS_DEFAULT_MAG_BIAS = 1.0


class ConstantMagnificationBiasSystematic(NumberCountsSystematic):
    """Simple constant magnification bias systematic.

    This systematic adds a constant magnification bias model for galaxy number
    contrast.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar mag_bias: the magnification bias.
    """

    def __init__(self, sacc_tracer: str):
        """Initialize the ConstantMagnificationBiasSystematic.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.mag_bias: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=CONSTANT_MAGNIFICATION_BIAS_DEFAULT_MAG_BIAS
            ),
        )

    def apply(
        self, tools: ModelingTools, tracer_arg: NumberCountsArgs
    ) -> NumberCountsArgs:
        """Apply a constant magnification bias systematic.

        :param tools: currently unused, but required by interface
        :param tracer_arg: a NumberCountsArgs object with values to be updated

        :returns: an updated NumberCountsArgs object
        """
        return replace(
            tracer_arg,
            mag_bias=(
                tracer_arg.z,
                np.ones_like(tracer_arg.z, dtype=np.float64) * self.mag_bias,
            ),
        )
