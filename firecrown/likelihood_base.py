"""Base classes for likelihood framework.

This module contains all abstract base classes and core types used throughout
the likelihood framework. It is designed to be dependency-free with respect to
the firecrown.likelihood package to avoid circular import issues.

Classes moved from:
- likelihood/_base.py: Likelihood, NamedParameters, Statistic, Source, Tracer, etc.
"""

# pylint: disable=too-many-lines
# This module consolidates base classes to avoid circular dependencies

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Generic, Literal, TypeVar, cast, final

import numpy as np
import numpy.typing as npt
import pyccl
import pyccl.nl_pt
import sacc
from pydantic import BaseModel, ConfigDict, Field
from scipy.interpolate import Akima1DInterpolator

from firecrown.data_types import DataVector, TheoryVector
from firecrown.modeling_tools import ModelingTools
from firecrown.updatable import (
    DerivedParameterCollection,
    ParamsMap,
    RequiredParameters,
    Updatable,
    UpdatableCollection,
    register_new_updatable_parameter,
)

# ============================================================================
# Classes from _likelihood.py
# ============================================================================


class Likelihood(Updatable):
    """Likelihood is an abstract class.

    Concrete subclasses represent specific likelihood forms (e.g. gaussian with
    constant covariance matrix, or Student's t, etc.).

    Concrete subclasses must have an implementation of both :meth:`read` and
    :meth:`compute_loglike`. Note that abstract subclasses of Likelihood might implement
    these methods, and provide other abstract methods for their subclasses to implement.
    """

    def __init__(
        self,
        *,
        parameter_prefix: None | str = None,
        raise_on_unused_parameter: bool = True,
    ) -> None:
        """Default initialization for a base Likelihood object.

        :params parameter_prefix: The prefix to prepend to all parameter names
        """
        super().__init__(parameter_prefix=parameter_prefix)
        self.raise_on_unused_parameter = raise_on_unused_parameter

    @abstractmethod
    def read(self, sacc_data: sacc.Sacc) -> None:
        """Read the covariance matrix for this likelihood from the SACC file.

        :param sacc_data: The SACC data object to be read
        """

    def make_realization_vector(self) -> npt.NDArray[np.float64]:
        """Create a new realization of the model.

        This new realization uses the previously computed theory vector and covariance
        matrix.

        :returns: the new realization of the theory vector
        """
        raise NotImplementedError(
            "This class does not implement make_realization_vector."
        )

    def make_realization(
        self, sacc_data: sacc.Sacc, add_noise: bool = True, strict: bool = True
    ) -> sacc.Sacc:
        """Create a new realization of the model.

        This realization uses the previously computed theory vector and covariance
        matrix.

        :param sacc_data: The SACC data object containing the covariance matrix
        :param add_noise: If True, add noise to the realization. If False, return
            only the theory vector.
        :param strict: If True, check that the indices of the realization cover
            all the indices of the SACC data object.

        :returns: the new SACC object containing the new realization
        """

    def compute_loglike_for_sampling(self, tools: ModelingTools) -> float:
        """Compute the log-likelihood of generic CCL data, swallowing some CCL errors.

         If CCL raises an error indicating an integration error, this function
         returns -np.inf.

        :param tools: the ModelingTools to be used in calculating the likelihood
        :returns: the log-likelihood
        """
        try:
            return self.compute_loglike(tools)
        except pyccl.errors.CCLError as e:
            if e.args[0].startswith("Error CCL_ERROR"):
                warnings.warn(f"CCL error:\n{e}\nin likelihood, returning -inf")
                return -np.inf
            raise

    @abstractmethod
    def compute_loglike(self, tools: ModelingTools) -> float:
        """Compute the log-likelihood of generic CCL data.

        :param tools: the ModelingTools to be used in calculating the likelihood
        :returns: the log-likelihood
        """


class NamedParameters:
    """Provides access to a set of parameters of a given set of types.

    Access to the parameters is provided by a type-safe interface. Each of the
    access functions assures that the parameter value it returns is of the
    specified type.

    """

    def __init__(
        self,
        mapping: (
            None
            | Mapping[
                str,
                str
                | int
                | bool
                | float
                | npt.NDArray[np.int64]
                | npt.NDArray[np.float64],
            ]
        ) = None,
    ):
        """Initialize the object from the supplied mapping of values.

        :param mapping: the mapping from strings to values used for initialization
        """
        if mapping is None:
            self.data = {}
        else:
            self.data = dict(mapping)

    def get_bool(self, name: str, default_value: None | bool = None) -> bool:
        """Return the named parameter as a bool.

        :param name: the name of the parameter to be returned
        :param default_value: the default value if the parameter is not found
        :returns: the value of the parameter (or the default value)
        """
        if default_value is None:
            val = self.data[name]
        else:
            val = self.data.get(name, default_value)

        assert isinstance(val, bool)
        return val

    def get_string(self, name: str, default_value: None | str = None) -> str:
        """Return the named parameter as a string.

        :param name: the name of the parameter to be returned
        :param default_value: the default value if the parameter is not found
        :returns: the value of the parameter (or the default value)
        """
        if default_value is None:
            val = self.data[name]
        else:
            val = self.data.get(name, default_value)

        assert isinstance(val, str)
        return val

    def get_int(self, name: str, default_value: None | int = None) -> int:
        """Return the named parameter as an int.

        :param name: the name of the parameter to be returned
        :param default_value: the default value if the parameter is not found
        :returns: the value of the parameter (or the default value)
        """
        if default_value is None:
            val = self.data[name]
        else:
            val = self.data.get(name, default_value)

        assert isinstance(val, int)
        return val

    def get_float(self, name: str, default_value: None | float = None) -> float:
        """Return the named parameter as a float.

        :param name: the name of the parameter to be returned
        :param default_value: the default value if the parameter is not found
        :returns: the value of the parameter (or the default value)
        """
        if default_value is None:
            val = self.data[name]
        else:
            val = self.data.get(name, default_value)

        assert isinstance(val, float)
        return val

    def get_int_array(self, name: str) -> npt.NDArray[np.int64]:
        """Return the named parameter as a numpy array of int.

        :param name: the name of the parameter to be returned
        :returns: the value of the parameter
        """
        tmp = self.data[name]
        assert isinstance(tmp, np.ndarray)
        val = tmp.view(dtype=np.int64)
        assert val.dtype == np.int64
        return val

    def get_float_array(self, name: str) -> npt.NDArray[np.float64]:
        """Return the named parameter as a numpy array of float.

        :param name: the name of the parameter to be returned
        :returns: the value of the parameter
        """
        tmp = self.data[name]
        assert isinstance(tmp, np.ndarray)
        val = tmp.view(dtype=np.float64)
        assert val.dtype == np.float64
        return val

    def to_set(
        self,
    ) -> set[
        str | int | bool | float | npt.NDArray[np.int64] | npt.NDArray[np.float64]
    ]:
        """Return the contained data as a set.

        :returns: the value of the parameter as a set
        """
        return set(self.data)

    def to_float_dict(self) -> dict[str, float]:
        """Return the contained data as a dictionary of floats.

        Sampling parameters must be floats; this is the form required to build a
        :class:`ParamsMap`. Any other type is a configuration error, and is
        reported naming the offending parameter.

        :returns: the contained data, with every value typed as a float
        :raises TypeError: if any contained value is not a float
        """
        result: dict[str, float] = {}
        for name, value in self.data.items():
            if not isinstance(value, float):
                raise TypeError(
                    f"Parameter {name} has type {type(value).__name__}; "
                    f"only float values can be used as sampling parameters."
                )
            result[name] = value
        return result

    def set_from_basic_dict(
        self,
        basic_dict: dict[
            str,
            str | float | int | bool | Sequence[float] | Sequence[int] | Sequence[bool],
        ],
    ) -> None:
        """Set the contained data from a dictionary of basic types.

        :param basic_dict: the mapping from strings to values used for initialization
        """
        for key, value in basic_dict.items():
            if isinstance(value, (str, float, int, bool)):
                self.data = dict(self.data, **{key: value})
            elif isinstance(value, Sequence):
                if all(isinstance(v, float) for v in value):
                    self.data = dict(self.data, **{key: np.array(value)})
                elif all(isinstance(v, bool) for v in value) or all(
                    isinstance(v, int) for v in value
                ):
                    self.data = dict(
                        self.data, **{key: np.array(value, dtype=np.int64)}
                    )
                else:
                    raise ValueError(f"Invalid type for sequence value: {value}")
            else:
                raise ValueError(f"Invalid type for value: {value}")

    def convert_to_basic_dict(
        self,
    ) -> dict[
        str,
        str | float | int | bool | Sequence[float] | Sequence[int] | Sequence[bool],
    ]:
        """Convert a NamedParameters object to a dictionary of built-in types.

        :returns: a dictionary containing the parameters as built-in Python types
        """
        basic_dict: dict[
            str,
            str | float | int | bool | Sequence[float] | Sequence[int] | Sequence[bool],
        ] = {}

        for key, value in self.data.items():
            if isinstance(value, (str, float, int, bool)):
                basic_dict[key] = value
            elif isinstance(value, np.ndarray):
                if value.dtype in (np.int64, np.float64):
                    basic_dict[key] = value.ravel().tolist()
                else:
                    raise ValueError(f"Invalid type for sequence value: {value}")
            else:
                raise ValueError(f"Invalid type for value: {value}")
        return basic_dict

    def __contains__(self, key: str) -> bool:
        """Check if a key is in the NamedParameters object.

        :param key: the key to check
        :returns: True if the key is in the NamedParameters object, False otherwise
        """
        return key in self.data


# ============================================================================
# Classes from _statistic.py
# ============================================================================


class StatisticUnreadError(RuntimeError):
    """Error raised when accessing an un-read statistic.

    Run-time error indicating an attempt has been made to use a statistic
    that has not had `read` called in it.
    """

    def __init__(self, stat: Statistic):
        """Initialize a new StatisticUnreadError.

        :param stat: the statistic that was accessed before `read` was called
        """
        msg = (
            f"The statistic {stat} was used for calculation before `read` "
            f"was called.\nIt may be that a likelihood factory function did not"
            f"call `read` before returning the likelihood."
        )
        super().__init__(msg)
        self.statistic = stat


class Statistic(Updatable):
    """The abstract base class for all physics-related statistics.

    Statistics read data from a SACC object as part of a multi-phase
    initialization. They manage a :class:`DataVector` and, given a
    :class:`ModelingTools` object, can compute a :class:`TheoryVector`.

    Statistics represent things like two-point functions and mass functions.
    """

    def __init__(self, parameter_prefix: None | str = None):
        """Initialize a new Statistic.

        Derived classes should make sure to class this method using:

        .. code-block:: python

            super().__init__(parameter_prefix=parameter_prefix)

        as the first thing they do in `__init__`.

        :param parameter_prefix: The prefix to prepend to all parameter names
        """
        super().__init__(parameter_prefix=parameter_prefix)
        self.sacc_indices: None | npt.NDArray[np.int64]
        self.ready = False
        self.computed_theory_vector = False
        self.theory_vector: None | TheoryVector = None

    def read(self, _: sacc.Sacc) -> None:
        """Read the data for this statistic and mark it as ready for use.

        Derived classes that override this function should make sure to call the
        base class method using:

        .. code-block:: python

            super().read(sacc_data)

        as the last thing they do.

        :param _: currently unused, but required by the interface.
        """
        assert len(self.get_data_vector()) > 0
        self.ready = True

    def _reset(self) -> None:
        """Reset this statistic.

        Derived classes that override this function should make sure to call the
        base class method using:

        .. code-block:: python

            super()._reset()

        as the last thing they do.
        """
        self.computed_theory_vector = False
        self.theory_vector = None

    @abstractmethod
    def get_data_vector(self) -> DataVector:
        """Gets the statistic data vector.

        :returns: The data vector.
        """

    @final
    def compute_theory_vector(self, tools: ModelingTools) -> TheoryVector:
        """Compute a statistic from sources, applying any systematics.

        :param tools: the modeling tools used to compute the theory vector.
        :returns: The computed theory vector.
        """
        if not self.is_updated():
            raise RuntimeError(
                f"The statistic {self} has not been updated with parameters."
            )
        self.theory_vector = self._compute_theory_vector(tools)
        self.computed_theory_vector = True

        return self.theory_vector

    @abstractmethod
    def _compute_theory_vector(self, tools: ModelingTools) -> TheoryVector:
        """Compute a statistic from sources, concrete implementation."""

    def get_theory_vector(self) -> TheoryVector:
        """Returns the last computed theory vector.

        Raises a RuntimeError if the vector has not been computed.

        :returns: The already-computed theory vector.
        """
        if not self.computed_theory_vector:
            raise RuntimeError(
                f"The theory for statistic {self} has not been computed yet."
            )
        assert self.theory_vector is not None, (
            "implementation error, "
            "computed_theory_vector is True but theory_vector is None"
        )
        return self.theory_vector


class GuardedStatistic(Updatable):
    """An internal class used to maintain state on statistics.

    :class:`GuardedStatistic` is used by the framework to maintain and
    validate the state of instances of classes derived from :class:`Statistic`.
    """

    def __init__(self, stat: Statistic):
        """Initialize the GuardedStatistic to contain the given :class:`Statistic`.

        :param stat: The statistic to wrap.
        """
        super().__init__()
        assert isinstance(stat, Statistic)
        self.statistic = stat

    def read(self, sacc_data: sacc.Sacc) -> None:
        """Read whatever data is needed from the given :class:`sacc.Sacc` object.

        After this function is called, the object should be prepared for the
        calling of the methods :meth:`get_data_vector` and
        :meth:`compute_theory_vector`.

        :param sacc_data: The SACC data object to read from.
        """
        if self.statistic.ready:
            raise RuntimeError("Firecrown has called read twice on a GuardedStatistic")
        self.statistic.read(sacc_data)

    def get_data_vector(self) -> DataVector:
        """Return the contained :class:`Statistic`'s data vector.

        :class:`GuardedStatistic` ensures that :meth:`read` has been called.
        first.

        :returns: The most recently calculated  data vector.
        """
        if not self.statistic.ready:
            raise StatisticUnreadError(self.statistic)
        return self.statistic.get_data_vector()

    def compute_theory_vector(self, tools: ModelingTools) -> TheoryVector:
        """Return the contained :class:`Statistic`'s computed theory vector.

        :class:`GuardedStatistic` ensures that :meth:`read` has been called.
        first.

        :param tools: the modeling tools used to compute the theory vector.
        :returns: The computed theory vector.
        """
        if not self.statistic.ready:
            raise StatisticUnreadError(self.statistic)
        return self.statistic.compute_theory_vector(tools)


class TrivialStatistic(Statistic):
    """A minimal statistic only to be used for testing Gaussian likelihoods.

    It returns a :class:`DataVector` and :class:`TheoryVector` each of which is
    three elements long. The SACC data provided to :meth:`TrivialStatistic.read`
    must supply the necessary values.
    """

    def __init__(self) -> None:
        """Initialize this statistic."""
        super().__init__()
        # Data and theory will both be of length self.count
        self.count = 3
        self.data_vector: None | DataVector = None
        self.mean: float = cast(
            float, register_new_updatable_parameter(default_value=0.0)
        )
        self.computed_theory_vector = False

    def read(self, sacc_data: sacc.Sacc) -> None:
        """Read the necessary items from the sacc data.

        :param sacc_data: The SACC data object to be read
        """
        our_data = sacc_data.get_mean(data_type="count")
        assert len(our_data) == self.count
        self.data_vector = DataVector.from_list(our_data)
        self.sacc_indices = np.arange(len(self.data_vector))
        super().read(sacc_data)

    @final
    def _required_parameters(self) -> RequiredParameters:
        """Return an empty RequiredParameters.

        :returns: an empty RequiredParameters.
        """
        return RequiredParameters([])

    @final
    def _get_derived_parameters(self) -> DerivedParameterCollection:
        """Return an empty DerivedParameterCollection.

        :returns: an empty DerivedParameterCollection.
        """
        return DerivedParameterCollection([])

    def get_data_vector(self) -> DataVector:
        """Return the data vector; raise exception if there is none.

        :returns: The data vector.
        """
        assert self.data_vector is not None
        return self.data_vector

    def _compute_theory_vector(self, _: ModelingTools) -> TheoryVector:
        """Return a fixed theory vector.

        :param _: unused, but required by the interface
        :returns: A fixed theory vector
        """
        return TheoryVector.from_list([self.mean] * self.count)


# ============================================================================
# Classes from _source.py
# ============================================================================


class SourceSystematic(Updatable):
    """An abstract systematic class (e.g., shear biases, photo-z shifts, etc.).

    This class currently has no methods at all, because the argument types for
    the `apply` method of different subclasses are different.
    """

    def read(self, sacc_data: sacc.Sacc) -> None:
        """Call to allow this object to read from the appropriate sacc data.

        :param sacc_data: The SACC data object to be read
        """


class Source(Updatable):
    """Abstract base class for all observables that can be correlated.

    Sources are used in the creation of two-point functions.
    """

    cosmo_hash: None | int
    tracers: Sequence[Tracer]

    def __init__(self, sacc_tracer: str) -> None:
        """Create a Source object that uses the named tracer.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        """
        super().__init__(parameter_prefix=sacc_tracer)
        self.sacc_tracer = sacc_tracer

    @abstractmethod
    def read_systematics(self, sacc_data: sacc.Sacc) -> None:
        """Abstract method to read the systematics for this source from the SACC file.

        :param sacc_data: The SACC data object to be read
        """

    @final
    def read(self, sacc_data: sacc.Sacc) -> None:
        """Read the data for this source from the SACC file.

        :param sacc_data: The SACC data object to be read
        """
        self.read_systematics(sacc_data)
        self._read(sacc_data)

    @abstractmethod
    def _read(self, sacc_data: sacc.Sacc) -> None:
        """Abstract method to read the data for this source from the SACC file.

        :param sacc_data: The SACC data object to be read
        """

    def _update_source(self, params: ParamsMap) -> None:
        """Method to update the source from the given ParamsMap.

        Any subclass that needs to do more than update its contained :class:`Updatable`
        objects should implement this method.

        :param params: the parameters to be used for the update
        """

    @final
    def _update(self, params: ParamsMap) -> None:
        """Implementation of Updatable interface method `_update`.

        This clears the current hash and tracer, and calls the abstract method
        `_update_source`, which must be implemented in all subclasses.

        :param params: the parameters to be used for the update
        """
        self.cosmo_hash = None
        self.tracers = []
        self._update_source(params)

    @abstractmethod
    def get_scale(self) -> float:
        """Abstract method to return the scale for this `Source`.

        :returns: the scale
        """

    @abstractmethod
    def create_tracers(self, tools: ModelingTools) -> tuple[Sequence[Tracer], object]:
        """Abstract method to create tracers for this Source.

        :param tools: The modeling tools used for creating the tracers
        """

    @final
    def get_tracers(self, tools: ModelingTools) -> Sequence[Tracer]:
        """Return the tracer for the given cosmology.

        This method caches its result, so if called a second time with the same
        cosmology, no calculation needs to be done.

        :param tools: The modeling tools used for creating the tracers
        :returns: the list of tracers
        """
        ccl_cosmo = tools.get_ccl_cosmology()

        cur_hash = hash(ccl_cosmo)
        if hasattr(self, "cosmo_hash") and self.cosmo_hash == cur_hash:
            return self.tracers

        self.tracers, _ = self.create_tracers(tools)
        self.cosmo_hash = cur_hash
        return self.tracers


class Tracer:
    """Extending the pyccl.Tracer object with additional information.

    Bundles together a pyccl.Tracer object with optional information about the
    underlying 3D field, or a pyccl.nl_pt.PTTracer and halo profiles.
    """

    @staticmethod
    def determine_field_name(field: None | str, tracer: None | str) -> str:
        """Gets a field name for a tracer.

        This function encapsulates the policy for determining the value to be
        assigned to the :attr:`field` attribute of a :class:`Tracer`.

        It is a static method only to keep it grouped with the class for which it is
        defining the initialization policy.

        :param field: the (stub) name of the field
        :param tracer: the name of the tracer
        :returns: the full name of the field
        """
        if field is not None:
            return field
        if tracer is not None:
            return tracer
        return "delta_matter"

    def __init__(
        self,
        tracer: pyccl.Tracer,
        tracer_name: None | str = None,
        field: None | str = None,
        pt_tracer: None | pyccl.nl_pt.PTTracer = None,
        halo_profile: None | pyccl.halos.HaloProfile = None,
        halo_2pt: None | pyccl.halos.Profile2pt = None,
    ):
        """Initialize a new Tracer based on the provided tracer.

        Note that the :class:`pyccl.Tracer` is not copied; we store a reference to the
        original tracer. Be careful not to accidentally share :class:`pyccl.Tracer`s.

        If no tracer_name is supplied, then the tracer_name is set to the name of the
        :class:`pyccl.Tracer` class that was used.

        If no `field` is given, then the attribute :attr:`field` is set to either
        (1) the tracer_name, if one was given, or (2) 'delta_matter'.

        :param tracer: the pyccl.Tracer used as the basis for this Tracer.
        :param tracer_name: optional name of the tracer.
        :param field: optional name of the field associated with the tracer.
        :param pt_tracer: optional non-linear perturbation theory tracer.
        """
        assert tracer is not None
        self.ccl_tracer = tracer
        self.tracer_name: str = tracer_name or tracer.__class__.__name__
        self.field = Tracer.determine_field_name(field, tracer_name)
        self.pt_tracer = pt_tracer
        self.halo_profile = halo_profile
        self.halo_2pt = halo_2pt

    @property
    def has_pt(self) -> bool:
        """Answer whether we have a perturbation theory tracer.

        :returns: True if we have a pt_tracer, and False if not.
        """
        return self.pt_tracer is not None

    @property
    def has_hm(self) -> bool:
        """Answer whether we have a halo model profile.

        Return True if we have a halo_profile, and False if not.
        """
        return self.halo_profile is not None


# Sources of galaxy distributions


@dataclass(frozen=True)
class SourceGalaxyArgs:
    """Class for galaxy based sources arguments."""

    z: npt.NDArray[np.float64]
    dndz: npt.NDArray[np.float64]

    scale: float = 1.0

    field: str = "delta_matter"


_SourceGalaxyArgsT = TypeVar("_SourceGalaxyArgsT", bound=SourceGalaxyArgs)


class SourceGalaxySystematic(SourceSystematic, Generic[_SourceGalaxyArgsT]):
    """Abstract base class for all galaxy-based source systematics."""

    @abstractmethod
    def apply(
        self, tools: ModelingTools, tracer_arg: _SourceGalaxyArgsT
    ) -> _SourceGalaxyArgsT:
        """Apply method to include systematics in the tracer_arg.

        :param tools: the modeling tools use to update the tracer arg
        :param tracer_arg: the original source galaxy tracer arg to which we
           apply the systematic.
        :returns: a new source galaxy tracer arg with the systematic applied
        """


SOURCE_GALAXY_SYSTEMATIC_DEFAULT_DELTA_Z = 0.0
SOURCE_GALAXY_SYSTEMATIC_DEFAULT_SIGMA_Z = 1.0
SOURCE_GALAXY_SYSTEMATIC_DEFAULT_SIGMA_V = 0.0


def dndz_shift_and_stretch_active(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    delta_z: float,
    sigma_z: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Shift and stretch the photo-z distribution using an active transformation.

    We use "makima" interpolation, a cubic spline method based on the modified Akima
    algorithm. This approach prevents overshooting when the data remains constant for
    more than two consecutive nodes. Additionally, we set `extrapolate=False` and we set
    extrapolated values to zero.

    The active transformation preserves the redshift array and modifies the dndz array.
    This transformation introduces an interpolation error on dndz.

    **Sign convention:** For the pure-shift case (:math:`\sigma_z = 1`), the
    transformed distribution satisfies:

    .. math::

        n'(z) = n(z + \delta_z)

    A positive :math:`\delta_z` therefore shifts the distribution toward *lower*
    redshifts (i.e. the peak moves to :math:`z_{\rm peak} - \delta_z`).

    .. note::
        This sign convention is **opposite** to the one used in the
        `Cosmosis Standard Library <https://github.com/cosmosis-developers/
        cosmosis-standard-library/blob/main/number_density/photoz_bias/
        photoz_bias.py>`_ ``photoz_bias`` module (additive mode), which
        implements :math:`n'(z) = n(z - \Delta z_{\rm CSL})`, so that a
        positive shift moves the distribution toward *higher* redshifts.
        The relationship between the two conventions is
        :math:`\delta_z = -\Delta z_{\rm CSL}`.

    :param z: the redshifts
    :param dndz: the dndz
    :param delta_z: the photo-z shift (positive values shift the distribution
        toward lower redshifts)
    :param sigma_z: the photo-z stretch
    :returns: the shifted and stretched dndz
    """
    if sigma_z <= 0.0:
        raise ValueError("Stretch Parameter must be positive")
    # We need a small padding to avoid extrapolation at the edges
    padding = 1.0e-8
    z_padded = np.concatenate([[z[0] - padding], z, [z[-1] + padding]])
    dndz_padded = np.concatenate([[dndz[0]], dndz, [dndz[-1]]])
    dndz_interp = Akima1DInterpolator(z_padded, dndz_padded, method="makima")
    dndz_mean = np.average(z, weights=dndz)

    z_new = (z - dndz_mean + delta_z) / sigma_z + dndz_mean
    # Apply the shift and stretch
    dndz = np.nan_to_num(dndz_interp(z_new, extrapolate=False) / sigma_z)
    dndz = np.clip(dndz, 0.0, None)

    return z, dndz


def dndz_shift_and_stretch_passive(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    delta_z: float,
    sigma_z: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Shift and stretch the photo-z distribution using a passive transformation.

    The passive transformation modifies the redshift array and preserves the dndz
    values. For the pure-shift case (:math:`\sigma_z = 1`), each tabulated redshift
    :math:`z_i` is replaced by :math:`z_i - \delta_z`, so the distribution is
    shifted toward *lower* redshifts when :math:`\delta_z > 0`. This is equivalent
    to evaluating the original distribution at :math:`z + \delta_z`:

    .. math::

        n'(z) = n(z + \delta_z)

    .. note::
        See :func:`dndz_shift_and_stretch_active` for details on the sign convention.

    :param z: the redshifts
    :param dndz: the dndz
    :param delta_z: the photo-z shift (positive values shift the distribution
        toward lower redshifts)
    :param sigma_z: the photo-z stretch
    :returns: the shifted and stretched dndz
    """
    if sigma_z <= 0.0:
        raise ValueError("Stretch Parameter must be positive")
    dndz_mean = np.average(z, weights=dndz)
    z_passive = sigma_z * (z - dndz_mean) - delta_z + dndz_mean
    z_passive_positive = z_passive >= 0.0
    z_new = np.atleast_1d(z_passive[z_passive_positive])
    dndz_new = np.atleast_1d(dndz[z_passive_positive] / sigma_z)

    return z_new, dndz_new


class SourceGalaxyPhotoZShift(
    SourceGalaxySystematic[_SourceGalaxyArgsT], Generic[_SourceGalaxyArgsT]
):
    r"""A photo-z shift bias.

    This systematic shifts the photo-z distribution by some amount ``delta_z``.
    The transformation applied is :math:`n'(z) = n(z + \delta_z)`, so a
    *positive* ``delta_z`` shifts the distribution toward *lower* redshifts.

    .. note::
        See :func:`dndz_shift_and_stretch_active` for details on the sign convention.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar delta_z: the photo-z shift (positive values shift the distribution
        toward lower redshifts).
    """

    def __init__(self, sacc_tracer: str, active: bool = True) -> None:
        """Create a PhotoZShift object, using the specified tracer name.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        :param active: whether to use and active or passive transformation
        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.delta_z: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=SOURCE_GALAXY_SYSTEMATIC_DEFAULT_DELTA_Z
            ),
        )
        if active:
            self._transform = dndz_shift_and_stretch_active
        else:
            self._transform = dndz_shift_and_stretch_passive

    def apply(
        self, tools: ModelingTools, tracer_arg: _SourceGalaxyArgsT
    ) -> _SourceGalaxyArgsT:
        """Apply a shift to the photo-z distribution of a source.

        :param tools: the modeling tools use to update the tracer arg
        :param tracer_arg: the original source galaxy tracer arg to which we
            apply the systematic.
        :returns: a new source galaxy tracer arg with the systematic applied
        """
        new_z, new_dndz = self._transform(
            tracer_arg.z, tracer_arg.dndz, self.delta_z, 1.0
        )
        return replace(tracer_arg, z=new_z, dndz=new_dndz)


class PhotoZShift(SourceGalaxyPhotoZShift[SourceGalaxyArgs]):
    """Photo-z shift systematic."""


class PhotoZShiftFactory(BaseModel):
    """Factory class for PhotoZShift objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["PhotoZShiftFactory"],
        Field(description="The type of the systematic."),
    ] = "PhotoZShiftFactory"

    def create(self, bin_name: str) -> PhotoZShift:
        """Create a PhotoZShift object with the given tracer name."""
        return PhotoZShift(bin_name)

    def create_global(self) -> PhotoZShift:
        """Create a PhotoZShift object with the given tracer name."""
        raise ValueError("PhotoZShift cannot be global.")


class SourceGalaxyPhotoZShiftandStretch(SourceGalaxyPhotoZShift[_SourceGalaxyArgsT]):
    r"""A photo-z shift & stretch bias.

    This systematic shifts and stretches the photo-z distribution by ``delta_z``
    and ``sigma_z``, respectively. The shift follows the same sign convention as
    :class:`SourceGalaxyPhotoZShift`: a *positive* ``delta_z`` shifts the
    distribution toward *lower* redshifts (i.e. :math:`n'(z) = n(z + \delta_z)`
    for the pure-shift case :math:`\sigma_z = 1`).

    .. note::
        See :func:`dndz_shift_and_stretch_active` for details on the sign convention.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar delta_z: the photo-z shift (positive values shift the distribution
        toward lower redshifts).
    :ivar sigma_z: the photo-z stretch.
    """

    def __init__(self, sacc_tracer: str, active: bool = True) -> None:
        """Create a PhotoZShift object, using the specified tracer name.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        :param active: whether to use and active or passive transformation
        """
        super().__init__(sacc_tracer)

        self.sigma_z: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=SOURCE_GALAXY_SYSTEMATIC_DEFAULT_SIGMA_Z
            ),
        )

        if active:
            self._transform = dndz_shift_and_stretch_active
        else:
            self._transform = dndz_shift_and_stretch_passive

    def apply(
        self, _: ModelingTools, tracer_arg: _SourceGalaxyArgsT
    ) -> _SourceGalaxyArgsT:
        """Apply a shift & stretch to the photo-z distribution of a source."""
        new_z, new_dndz = self._transform(
            tracer_arg.z, tracer_arg.dndz, self.delta_z, self.sigma_z
        )
        return replace(tracer_arg, z=new_z, dndz=new_dndz)


class PhotoZShiftandStretch(SourceGalaxyPhotoZShiftandStretch[SourceGalaxyArgs]):
    """Photo-z shift and stretch systematic."""


class PhotoZShiftandStretchFactory(BaseModel):
    """Factory class for PhotoZShiftandStretch objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["PhotoZShiftandStretchFactory"],
        Field(description="The type of the systematic."),
    ] = "PhotoZShiftandStretchFactory"

    def create(self, bin_name: str) -> PhotoZShiftandStretch:
        """Create a PhotoZShiftandStretch object with the given tracer name."""
        return PhotoZShiftandStretch(bin_name)

    def create_global(self) -> PhotoZShiftandStretch:
        """Create a PhotoZShiftandStretch object with the given tracer name."""
        raise ValueError("PhotoZShiftandStretch cannot be global.")


def _convolve_dndz_fog(
    z: npt.NDArray[np.float64],
    dndz: npt.NDArray[np.float64],
    sigma_v: float,
    kernel: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convolve a redshift distribution with a velocity dispersion kernel.

    The convolution integral is a sum over offsets up to 10 standard deviations of
    the kernel, in steps of 0.05 standard deviations. The steps do not depend on the
    redshift grid, which can be non-uniform. Between the grid points, dndz is
    interpolated with the "makima" method. Outside the grid, dndz is zero.

    :param z: the redshifts, in increasing order
    :param dndz: the dndz, with any normalization
    :param sigma_v: the velocity dispersion in km/s
    :param kernel: the kernel as a function of the offset in standard deviations, with
        any normalization
    :returns: the redshifts and the convolved dndz
    """
    if sigma_v < 0.0:
        raise ValueError("The velocity dispersion sigma_v must not be negative")
    if sigma_v == 0.0:
        return z, dndz

    z_mean = np.trapezoid(z * dndz, z) / np.trapezoid(dndz, z)
    sigma_s = (1.0 + z_mean) * sigma_v / (pyccl.physical_constants.CLIGHT * 1.0e-3)

    offsets: npt.NDArray[np.float64] = np.arange(-200, 201, dtype=np.float64)
    offsets *= 0.05
    weights = kernel(offsets)
    weights /= np.sum(weights)

    dndz_interp = Akima1DInterpolator(z, dndz, method="makima")
    dndz_offsets = dndz_interp(z[:, np.newaxis] - sigma_s * offsets, extrapolate=False)
    dndz_new = np.nan_to_num(dndz_offsets) @ weights

    return z, np.clip(dndz_new, 0.0, None)


def dndz_stretch_fog_gaussian(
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
    :param sigma_v: the velocity dispersion within the redshift bin in km/s. A
        negative value raises a ValueError.
    :returns: the redshifts and the convolved dndz
    """
    return _convolve_dndz_fog(z, dndz, sigma_v, lambda x: np.exp(-0.5 * x**2))


def dndz_stretch_fog_lorentzian(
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
    :param sigma_v: the velocity dispersion within the redshift bin in km/s. A
        negative value raises a ValueError.
    :returns: the redshifts and the convolved dndz
    """
    return _convolve_dndz_fog(
        z, dndz, sigma_v, lambda x: np.exp(-np.sqrt(2.0) * np.abs(x))
    )


class SourceGalaxySpecZStretch(
    SourceGalaxySystematic[_SourceGalaxyArgsT], Generic[_SourceGalaxyArgsT]
):
    """A spec-z convolution for the Fingers-of-God (FoG) effect.

    This systematic convolves the spec-z distribution with a kernel to model
    the FoG effect.

    The following parameters are special Updatable parameters, which means that
    they can be updated by the sampler, sacc_tracer is going to be used as a
    prefix for the parameters:

    :ivar sigma_v: the velocity dispersion within the redshift bin in km/s.
    """

    def __init__(
        self,
        sacc_tracer: str,
        kernel: Literal["gaussian", "lorentzian"] = "gaussian",
    ) -> None:
        """Create a SpecZStretch object, using the specified tracer name.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.
        :param kernel: the kernel of the convolution, see
            :func:`dndz_stretch_fog_gaussian` and :func:`dndz_stretch_fog_lorentzian`.
            Any other value raises a ValueError.
        """
        super().__init__(parameter_prefix=sacc_tracer)

        self.sigma_v: float = cast(
            float,
            register_new_updatable_parameter(
                default_value=SOURCE_GALAXY_SYSTEMATIC_DEFAULT_SIGMA_V
            ),
        )

        match kernel:
            case "gaussian":
                self._transform = dndz_stretch_fog_gaussian
            case "lorentzian":
                self._transform = dndz_stretch_fog_lorentzian
            case _:
                raise ValueError(f"Unknown Fingers-of-God kernel: {kernel}")

    def apply(
        self, tools: ModelingTools, tracer_arg: _SourceGalaxyArgsT
    ) -> _SourceGalaxyArgsT:
        """Apply a convolution to the spec-z distribution of a source.

        :param tools: currently unused, but required by interface
        :param tracer_arg: the original source galaxy tracer arg to which we
            apply the systematic.
        :returns: a new source galaxy tracer arg with the systematic applied
        """
        new_z, new_dndz = self._transform(tracer_arg.z, tracer_arg.dndz, self.sigma_v)
        return replace(tracer_arg, z=new_z, dndz=new_dndz)


class SourceGalaxySelectField(
    SourceGalaxySystematic[_SourceGalaxyArgsT], Generic[_SourceGalaxyArgsT]
):
    """The source galaxy select field systematic.

    A systematic that allows specifying the 3D field that will be used
    to select the 3D power spectrum when computing the angular power
    spectrum.

    The angular power spectrum of two tracers uses the 3D power spectrum named
    ``"field0:field1"``, with the fields in the order of the tracers. A
    :class:`firecrown.modeling_tools.PowerspectrumModifier` registers a power
    spectrum under such a name. If the named power spectrum does not exist, a
    ValueError is raised, unless one of the tracers is a perturbation theory or halo
    model tracer. In that case the power spectrum is computed with that model and the
    selected field is not used.
    """

    def __init__(self, field: str = "delta_matter"):
        """Specify which 3D field should be used when computing angular power spectra.

        :param field: the name of the 3D field that is associated to the tracer.
        """
        super().__init__()
        self.field = field

    def apply(
        self, tools: ModelingTools, tracer_arg: _SourceGalaxyArgsT
    ) -> _SourceGalaxyArgsT:
        """Apply method to include systematics in the tracer_arg.

        :param tools: the modeling tools used to update the tracer_arg
        :param tracer_arg: the original source galaxy tracer arg to which we
            apply the systematics.
        :returns: a new source galaxy tracer arg with the systematic applied
        """
        return replace(tracer_arg, field=self.field)


class SourceGalaxySelectFieldFactory(BaseModel):
    """Factory class for SourceGalaxySelectField objects.

    Used as a global systematic, it selects the 3D field of every source created by a
    weak lensing or number counts factory.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Annotated[
        Literal["SourceGalaxySelectFieldFactory"],
        Field(description="The type of the systematic."),
    ] = "SourceGalaxySelectFieldFactory"

    field_name: Annotated[
        str,
        Field(description="The name of the 3D field associated with the tracers."),
    ]

    def create(self, bin_name: str) -> SourceGalaxySelectField[SourceGalaxyArgs]:
        """Required by the interface, but raises an error.

        SourceGalaxySelectField systematics cannot be per-bin.
        """
        raise ValueError("SourceGalaxySelectField cannot be per-bin.")

    def create_global(self) -> SourceGalaxySelectField[SourceGalaxyArgs]:
        """Create a SourceGalaxySelectField object for the field ``field_name``."""
        return SourceGalaxySelectField(field=self.field_name)


class SourceGalaxy(Source, Generic[_SourceGalaxyArgsT], ABC):
    """Source class for galaxy based sources."""

    tracer_args: _SourceGalaxyArgsT

    def __init__(
        self,
        *,
        sacc_tracer: str,
        systematics: None | Sequence[SourceGalaxySystematic[_SourceGalaxyArgsT]] = None,
    ):
        """Initialize the SourceGalaxy object.

        :param sacc_tracer: the name of the tracer in the SACC file. This is used
            as a prefix for its parameters.

        """
        super().__init__(sacc_tracer)

        self.sacc_tracer = sacc_tracer
        self.current_tracer_args: None | _SourceGalaxyArgsT = None
        self.systematics: UpdatableCollection[
            SourceGalaxySystematic[_SourceGalaxyArgsT]
        ] = UpdatableCollection(systematics)

    def read_systematics(self, sacc_data: sacc.Sacc) -> None:
        """Read the systematics for this source from the SACC file.

        :param sacc_data: The SACC data object to be read
        """
        for systematic in self.systematics:
            systematic.read(sacc_data)

    def _read(self, sacc_data: sacc.Sacc) -> None:
        """Read the galaxy redshift distribution model from a sacc file.

        All derived classes must call this method in their own `_read` method
        after they have read their own data and initialized their tracer_args.

        :param sacc_data: The SACC data object to be read
        """
        try:
            tracer_args = self.tracer_args
        except AttributeError as exc:
            raise RuntimeError(
                "Must initialize tracer_args before calling _read on SourceGalaxy"
            ) from exc

        tracer = sacc_data.get_tracer(self.sacc_tracer)

        z = tracer.z.copy().flatten()
        nz = tracer.nz.copy().flatten()
        indices = np.argsort(z)
        z = z[indices]
        nz = nz[indices]

        self.tracer_args = replace(
            tracer_args,
            z=z,
            dndz=nz,
        )
