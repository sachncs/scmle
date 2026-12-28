"""Independent reference calculations for the IPW and AIPW effects."""

from collections.abc import Mapping
import dataclasses
import functools
import logging
from typing import Any

import numpy
from scipy import optimize
from scipy import special

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.covariance import Covariance
from scmle.evaluation.parameter_estimation.weighting import Arms
from scmle.evaluation.parameter_estimation.weighting import Weighting

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reference:
    """An independent recomputation of a primary IPW or AIPW fit.

    Attributes:
        values: Outcome vector.
        coefficients: ATE vector from the primary fit.
        policy: Supplies the cross-fitting folds, reference tolerance,
            propensity clip and covariance kind.
        clusters: Optional cluster labels for clustered uncertainty.
    """

    values: numpy.ndarray
    coefficients: numpy.ndarray
    policy: Config
    clusters: numpy.ndarray | None = None

    def horvitz(
        self, design: numpy.ndarray, treatment: numpy.ndarray
    ) -> dict[str, Any]:
        """Recomputes IPW propensities with an independent BFGS calculation.

        Args:
            design: Design matrix of the propensity model.
            treatment: 0/1 treatment of every row.

        Returns:
            A dictionary with the method, whether the optimizer converged,
            the reference ATE, its absolute difference from the primary ATE,
            the reference variance and its status, ``passed`` (converged and
            within ten times the tolerance), and the optimizer message.
        """
        policy = self.policy
        result = self.bfgs(design, treatment)
        raw = special.expit(design @ result.x)
        propensity = numpy.clip(raw, policy.clip, 1.0 - policy.clip)
        ate, variance, evidence = Weighting(
            treatment=treatment, values=self.values, propensity=propensity
        ).hajek((design, raw), self.clusters, policy.covariance)
        difference = float(abs(ate - self.coefficients[0]))
        return {
            "method": "scipy.optimize.minimize:BFGS_propensity",
            "converged": bool(result.success),
            "reference_ate": ate,
            "max_absolute_difference": difference,
            "variance": variance,
            "variance_method": evidence["uncertainty_method"],
            "variance_status": (
                "declared_influence_calculation_not_independently_verified"
            ),
            "passed": bool(
                result.success and difference <= policy.reference * 10
            ),
            "message": str(result.message),
        }

    def augmented(self, inputs: Mapping[str, numpy.ndarray]) -> dict[str, Any]:
        """Recomputes the augmented IPW score with an independent reference.

        Args:
            inputs: Arrays from the primary fit. Without cross-fitting only
                the `nuisance_design` and `treatment` entries are used; the
                reference refits the nuisance models itself.

        Returns:
            A dictionary with the method, whether the propensity optimizer
            converged, the reference ATE, its absolute difference from the
            primary ATE, the reference variance and its status, ``passed``,
            and the optimizer message.  With cross-fitting it is the result
            of `crossfit`.
        """
        policy = self.policy
        values = self.values
        if policy.folds > 1:
            return self.crossfit(inputs)
        design = inputs["nuisance_design"]
        treatment = inputs["treatment"]
        fit = self.bfgs(design, treatment)
        propensity = numpy.clip(
            special.expit(design @ fit.x), policy.clip, 1.0 - policy.clip
        )
        treated = treatment == 1.0
        control = ~treated
        treated_coefficients = numpy.linalg.lstsq(
            design[treated], values[treated], rcond=None
        )[0]
        control_coefficients = numpy.linalg.lstsq(
            design[control], values[control], rcond=None
        )[0]
        score = Weighting(
            treatment=treatment, values=values, propensity=propensity
        ).aipw(design @ treated_coefficients, design @ control_coefficients)
        ate, variance, method, difference = self.verdict(score)
        return {
            "method": "scipy.optimize.minimize:BFGS_plus_lstsq",
            "converged": bool(fit.success),
            "reference_ate": ate,
            "max_absolute_difference": difference,
            "variance": variance,
            "variance_method": method,
            "variance_status": (
                "declared_influence_calculation_not_independently_verified"
            ),
            "passed": bool(fit.success and difference <= policy.reference * 10),
            "message": str(fit.message),
        }

    def crossfit(self, inputs: Mapping[str, numpy.ndarray]) -> dict[str, Any]:
        """Independently recomputes each cross-fitted AIPW validation score.

        Args:
            inputs: Arrays from the primary fit: the nuisance design, the
                treatment and the fold assignments.

        Returns:
            A dictionary comparing the reference cross-fitted ATE with the
            primary ATE, with per-fold records and ``passed``.

        Raises:
            ValueError: If the fold assignments do not cover every row, or
                an outcome design is rank deficient.
        """
        assignments = numpy.asarray(inputs["fold_assignments"], dtype=int)
        if len(assignments) != len(self.values):
            logger.debug("refused cross-fitting reference: fold assignments")
            raise errors.InputError(
                "cross-fitting reference fold assignments are invalid"
            )
        scores = numpy.empty(len(self.values), dtype=float)
        records = []
        for fold in range(self.policy.folds):
            validation = assignments == fold
            scores[validation], record = self.refold(
                inputs, assignments != fold, fold
            )
            records.append(record)
        ate, variance, method, difference = self.verdict(scores)
        converged = all(record["converged"] for record in records)
        return {
            "method": (
                "scipy.optimize.minimize:BFGS_plus_lstsq_per_training_fold"
            ),
            "converged": converged,
            "reference_ate": ate,
            "max_absolute_difference": difference,
            "variance": variance,
            "variance_method": method,
            "variance_status": (
                "declared_influence_calculation_not_independently_verified"
            ),
            "folds": records,
            "passed": bool(
                converged and difference <= self.policy.reference * 10
            ),
        }

    def refold(
        self,
        inputs: Mapping[str, numpy.ndarray],
        training: numpy.ndarray,
        fold: int,
    ) -> tuple[numpy.ndarray, dict[str, int | bool | str]]:
        """Refits one fold's nuisance models and scores its held-out rows.

        Args:
            inputs: Arrays from the primary fit: the nuisance design and the
                treatment.
            training: Mask of the fold's training rows.
            fold: Index of the fold.

        Returns:
            The reference AIPW scores of the held-out rows and the fold's
            optimizer record.

        Raises:
            ValueError: If an outcome design is rank deficient.
        """
        policy = self.policy
        design = inputs["nuisance_design"]
        treatment = inputs["treatment"]
        validation = ~training
        rows = design[training]
        arm = treatment[training]
        held = design[validation]
        fit = self.bfgs(rows, arm)
        propensity = numpy.clip(
            special.expit(held @ fit.x), policy.clip, 1.0 - policy.clip
        )
        control, treated = Arms(
            design=rows,
            values=self.values[training],
            treated=arm == 1.0,
            control=arm == 0.0,
        ).predict(held, "aipw_ate reference outcome design is not identifiable")
        scores = Weighting(
            treatment=treatment[validation],
            values=self.values[validation],
            propensity=propensity,
        ).aipw(treated, control)
        return scores, {
            "fold": fold,
            "converged": bool(fit.success),
            "message": str(fit.message),
        }

    def bfgs(
        self, design: numpy.ndarray, treatment: numpy.ndarray
    ) -> optimize.OptimizeResult:
        """Fits the logistic propensity model independently with BFGS.

        Args:
            design: Propensity design matrix.
            treatment: 0/1 treatment of every row of `design`.

        Returns:
            The optimizer result, started from zero coefficients.
        """
        objective = functools.partial(
            self.likelihood, design=design, treatment=treatment
        )
        return optimize.minimize(
            lambda candidate: objective(candidate)[0],
            numpy.zeros(design.shape[1]),
            jac=lambda candidate: objective(candidate)[1],
            method="BFGS",
            options={"gtol": self.policy.reference, "maxiter": 1000},
        )

    @staticmethod
    def likelihood(
        candidate: numpy.ndarray,
        design: numpy.ndarray,
        treatment: numpy.ndarray,
    ) -> tuple[float, numpy.ndarray]:
        """Returns the negative Bernoulli log-likelihood and its gradient.

        Args:
            candidate: Propensity-model coefficients.
            design: Propensity design matrix.
            treatment: 0/1 treatment of every row of `design`.

        Returns:
            The objective value and its gradient with respect to
            `candidate`.
        """
        logits = design @ candidate
        probabilities = special.expit(logits)
        value = -float(
            numpy.sum(treatment * logits - numpy.logaddexp(0.0, logits))
        )
        gradient = design.T @ (probabilities - treatment)
        return value, gradient

    def verdict(self, scores: numpy.ndarray) -> tuple[float, float, str, float]:
        """Compares a reference AIPW estimate with the primary one.

        Args:
            scores: Reference AIPW score of every row.

        Returns:
            The reference ATE, its variance, the variance method and the
            absolute difference from the primary ATE.  Errors from the
            variance calculation propagate.
        """
        ate = float(numpy.mean(scores))
        variance, uncertainty = Covariance.named(
            self.policy.covariance
        ).disperse(scores - ate, self.clusters)
        difference = float(abs(ate - self.coefficients[0]))
        return ate, variance, uncertainty["method"], difference
