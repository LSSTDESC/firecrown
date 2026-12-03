"""The Student-t likelihood."""

from __future__ import annotations
from typing import cast

import numpy as np
import numpy.typing as npt

from firecrown.likelihood._gaussfamily import GaussFamily
from firecrown.likelihood_base import Statistic
from firecrown.modeling_tools import ModelingTools
from firecrown.updatable import register_new_updatable_parameter


class StudentT(GaussFamily):
    r"""A Student's t likelihood based on chi-squared.

    This distribution is appropriate when the covariance has been obtained
    from a finite number of simulations. See Sellentin & Heavens
    (2016; arXiv:1511.05969). As the number of simulations increases, the
    T-distribution approaches a Gaussian.
    """

    def __init__(
        self,
        statistics: list[Statistic],
        nu: None | float = None,
    ):
        """Initialize a StudentT object.

        :param statistics: The statistics to use in the likelihood
        :param nu: The degrees of freedom of the T-distribution
        """
        super().__init__(statistics)
        self.nu: float = cast(
            float, register_new_updatable_parameter(nu, default_value=3.0)
        )

    def compute_loglike(self, tools: ModelingTools) -> float:
        """Evaluate the chi-squared term without the distribution's normalization.

        :param tools: The modeling tools used to compute the likelihood.
        :returns: The log-likelihood.
        """
        chi2 = self.compute_chisq(tools)
        return -0.5 * self.nu * np.log(1.0 + chi2 / (self.nu - 1.0))

    def make_realization_vector(self) -> npt.NDArray[np.float64]:
        """Random draws from the Student's t likelihood are not supported.

        :raises NotImplementedError: always.
        """
        raise NotImplementedError("StudentT does not support realizations.")
