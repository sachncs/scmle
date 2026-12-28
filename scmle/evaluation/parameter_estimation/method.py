"""The estimator base class, with one registered subclass per estimator.

Each estimator kind a `Config` names (`linear`, `bayesian_ate`, ...) is a
subclass that registers itself under that name through `__init_subclass__`.
The subclass carries what differs between estimators: the policy fields it
accepts, the input checks it adds, the likelihood it declares and the fit
itself. This module imports no estimator, so `Config` can look a kind up
when it validates; the estimator modules register on import, and the
package imports all of them.
"""

import abc
import logging
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.covariance import Covariance
from scmle.evaluation.parameter_estimation.declaration import (
    DEFAULT_REML_VARIANCE_BOUNDS,
)
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import Prior

if TYPE_CHECKING:
    from scmle.evaluation.parameter_estimation.config import Config
    from scmle.evaluation.parameter_estimation.inputs import Sample
    from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)

# The policy fields only some estimators accept; `Config.encode` keeps the
# ones in the estimator's `keeps` and leaves the others out.
OPTIONAL = (
    "treatment",
    "causal_assumptions",
    "continuous_treatment_assumptions",
    "cap",
    "clip",
    "folds",
    "hierarchical_assumptions",
    "hierarchy",
    "bounds",
    "slope",
)


class Method(abc.ABC):
    """One estimator kind, fitted under one policy.

    Attributes:
        policy: The estimation policy the estimator runs under.
        kinds: Every registered estimator class, by kind name.
        kind: The estimator name a `Config` gives to select the class.
        likelihood: The likelihood the estimand must declare.
        keeps: The optional policy fields the estimator accepts.
    """

    __slots__ = ("policy",)

    kinds: ClassVar[dict[str, type["Method"]]] = {}
    kind: ClassVar[str] = ""
    likelihood: ClassVar[str] = "gaussian"
    keeps: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, *, policy: "Config") -> None:
        """Holds the policy.

        Args:
            policy: The estimation policy the estimator runs under.
        """
        self.policy = policy

    def __init_subclass__(cls, kind: str = "", **kwargs: Any) -> None:
        """Registers a subclass under the estimator name it declares.

        Args:
            kind: The estimator name; empty for an abstract family class.
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if kind:
            cls.kind = kind
            Method.kinds[kind] = cls

    @classmethod
    def named(cls, kind: str) -> type["Method"]:
        """Returns the estimator class registered under a name.

        Args:
            kind: The estimator name.

        Returns:
            The registered class.

        Raises:
            ValueError: If no estimator is registered under the name.
        """
        if kind not in Method.kinds:
            logger.debug("refused estimator: %s is not registered", kind)
            raise errors.InputError(f"unknown estimator: {kind}")
        return Method.kinds[kind]

    @classmethod
    def resolve(cls, policy: "Config") -> type["Method"]:
        """Returns the class that fits a policy; a family may refine it.

        Args:
            policy: The estimation policy.

        Returns:
            This class.
        """
        del policy
        return cls

    @classmethod
    def create(cls, policy: "Config") -> "Method":
        """Builds the estimator a policy names.

        Args:
            policy: The estimation policy.

        Returns:
            An instance of the registered class for `policy.estimator`.
        """
        chosen = cls.named(policy.estimator).resolve(policy)
        logger.debug("estimator %s selected", chosen.__name__)
        return chosen(policy=policy)

    @classmethod
    def validate(cls, policy: "Config") -> None:
        """Validates the estimator-specific fields of a policy.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If a field does not suit the estimator.
        """
        cls.declare(policy)
        cls.confine(policy)

    @classmethod
    def declare(cls, policy: "Config") -> None:
        """Rejects a prior, which only the Bayesian estimators accept.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the policy carries a prior.
        """
        if policy.prior is not None:
            raise errors.InputError(
                "a Bayesian prior is supported only by bayesian_linear or "
                "bayesian_ate"
            )

    @classmethod
    def confine(cls, policy: "Config") -> None:
        """Rejects the hierarchical-only fields.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If a hierarchical-only field is set.
        """
        if policy.slope is not None:
            raise errors.InputError(
                "random_slope_position is supported only by hierarchical_linear"
            )
        if policy.hierarchy != "moment_gls":
            raise errors.InputError(
                "hierarchical_method is supported only by hierarchical_linear"
            )
        if policy.bounds != DEFAULT_REML_VARIANCE_BOUNDS:
            raise errors.InputError(
                "reml_variance_bounds is supported only by hierarchical_linear"
            )

    @classmethod
    def change(
        cls,
        policy: "Config",
        alternative: numpy.ndarray,
        baseline: numpy.ndarray,
    ) -> dict[str, float]:  # handled: default the causal estimator overrides
        """The estimator's own fields of a prior-sensitivity alternative.

        Args:
            policy: The estimation policy.
            alternative: Coefficients refitted under another prior.
            baseline: Coefficients of the declared prior.

        Returns:
            No fields: only a causal estimator reports one.
        """
        del policy, alternative, baseline
        return {}

    @property
    def prior(
        self,
    ) -> Prior | None:  # handled: no prior unless a Bayesian estimator
        """The prior the sensitivity report varies; None for most estimators.

        Returns:
            None.
        """
        return None

    def admit(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
        estimand: Estimand,
    ) -> None:
        """Checks the inputs against the policy before any row is dropped.

        Args:
            matrix: Complete feature matrix.
            values: Complete outcome vector.
            clusters: Validated cluster labels, or None.
            estimand: Scientific estimand.

        Raises:
            ValueError: If the row counts differ, cluster labels are missing
                or not allowed, the random slope lies outside the features,
                or the estimand likelihood does not match the estimator.
        """
        if matrix.shape[0] != len(values):
            raise errors.InputError(
                "features and outcome must have the same row count"
            )
        Covariance.named(self.policy.covariance).require(clusters)
        self.group(clusters)
        slope = self.policy.slope
        if slope is not None and slope >= matrix.shape[1]:
            raise errors.InputError(
                "random_slope_position is outside the feature matrix"
            )
        if estimand.likelihood != self.likelihood:
            raise errors.InputError(
                "estimand likelihood does not match estimator: "
                f"expected {self.likelihood}, got {estimand.likelihood}"
            )

    def group(
        self, clusters: numpy.ndarray | None
    ) -> None:  # handled: default a family overrides
        """Checks the cluster labels against the estimator; a no-op here.

        Args:
            clusters: Validated cluster labels, or None.
        """
        del clusters

    def screen(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Any | None,
    ) -> None:  # handled: default a family overrides
        """Checks the rows kept after missing values; a no-op here.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector of the kept rows.
            clusters: The cluster labels as the caller supplied them.
        """
        del matrix, values, clusters

    def position(self, matrix: numpy.ndarray) -> None:
        """Checks the treatment position of a causal estimator.

        Args:
            matrix: Feature matrix of the kept rows.

        Raises:
            ValueError: If the treatment position is missing or outside the
                feature matrix.
        """
        if self.policy.treatment is None:
            raise errors.InputError(
                f"{self.policy.estimator} requires treatment_position"
            )
        if not 0 <= self.policy.treatment < matrix.shape[1]:
            raise errors.InputError(
                "treatment_position is outside the feature matrix"
            )

    @abc.abstractmethod
    def fit(self, sample: "Sample") -> "Fit":
        """Fits the estimator to the checked rows.

        Args:
            sample: The checked rows and their estimand.

        Returns:
            The fitted quantities.
        """
