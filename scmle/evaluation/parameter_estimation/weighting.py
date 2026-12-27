"""Influence-function variance, Hajek weighting and outcome regressions.

These pieces are shared by the causal estimators and their independent
reference calculations.

Estimated propensity. Treating the fitted propensity score as known
overstates the IPW variance (Hirano, Imbens and Ridder 2003, Econometrica
71(4); Lunceford and Davidian 2004, Statistics in Medicine 23(19)): on the
C3 calibration world the known-score influence gave a standard error of
0.135 against an empirical 0.095 and covered 0.997 (plan claim C3 R10).
`Projection` adds the logistic fit's estimating equation to the stack, so
the influence carries the correction ``A I^-1 S_i``.
"""

import abc
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.declaration import CovarianceKind
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import MIN_INFLUENCE_ROWS
from scmle.evaluation.parameter_estimation.inputs import Sample

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dispersion(abc.ABC):
    """The variance of a causal estimate from its influence scores.

    Each subclass names the covariance kind it serves in `kind`, and
    `__init_subclass__` registers it in `kinds`, so `measure` picks the
    calculation without a ladder on the kind.

    Attributes:
        influence: Centered observation-level influence scores.
        clusters: Cluster label of each row, or None.
    """

    kinds: ClassVar[dict[str, type["Dispersion"]]] = {}
    kind: ClassVar[str] = ""

    influence: numpy.ndarray
    clusters: numpy.ndarray | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its covariance kind.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        Dispersion.kinds[cls.kind] = cls

    @staticmethod
    def center(influence: numpy.ndarray) -> numpy.ndarray:
        """Validates observation-level influence scores and centers them.

        Args:
            influence: Observation-level influence scores.

        Returns:
            The scores minus their mean.

        Raises:
            ValueError: If the scores are not one-dimensional, are fewer
                than two, or are not finite.
        """
        scores = numpy.asarray(influence, dtype=float)
        if scores.ndim != 1:
            raise errors.InputError("influence scores must have shape (rows,)")
        if len(scores) < MIN_INFLUENCE_ROWS:
            raise errors.InputError(
                "influence uncertainty needs at least two rows"
            )
        if not numpy.isfinite(scores).all():
            raise errors.InputError(
                "influence scores must contain only finite values"
            )
        centered: numpy.ndarray = scores - numpy.mean(scores)
        return centered

    @classmethod
    def measure(
        cls,
        influence: numpy.ndarray,
        covariance: CovarianceKind,
        clusters: numpy.ndarray | None,
    ) -> tuple[float, dict[str, Any]]:
        """Computes IID or finite-sample clustered influence uncertainty.

        This is intentionally separate from the HC3 and regression sandwich
        paths: causal ATE uncertainty is defined over an influence
        function, not over a model residual score.

        Args:
            influence: Observation-level influence scores.
            covariance: ``iid`` or ``clustered`` uncertainty.
            clusters: Cluster label of each row; needed for ``clustered``.

        Returns:
            The variance of the estimate and a dictionary describing the
            method (with cluster diagnostics for clustered uncertainty).

        Raises:
            ValueError: If the scores are rejected by `center`; if
                `covariance` is neither ``iid`` nor ``clustered``; or if the
                clustered calculation rejects its labels or its variance.
        """
        centered = cls.center(influence)
        if covariance not in cls.kinds:
            logger.debug("refused influence covariance kind %s", covariance)
            raise errors.InputError(
                "causal influence uncertainty supports only iid or clustered "
                "covariance"
            )
        return cls.kinds[covariance](
            influence=centered, clusters=clusters
        ).estimate()

    @abc.abstractmethod
    def estimate(self) -> tuple[float, dict[str, Any]]:
        """Computes the variance of the estimate.

        Returns:
            The variance and a dictionary describing the method.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Iid(Dispersion):
    """Uncertainty that treats every row as an independent unit."""

    kind: ClassVar[str] = "iid"

    def estimate(self) -> tuple[float, dict[str, Any]]:
        """Computes the variance from the rows' centered scores.

        Returns:
            The variance of the mean score and the method description.
        """
        variance = float(
            numpy.sum(self.influence**2)
            / (len(self.influence) - 1)
            / len(self.influence)
        )
        return variance, {
            "method": "iid_centered_influence_function",
            "centered": True,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Clustered(Dispersion):
    """Uncertainty that treats every declared cluster as one unit.

    The centered scores are summed within clusters and the finite-sample
    correction ``G / (G - 1) * (n - 1) / n`` is applied.
    """

    kind: ClassVar[str] = "clustered"

    def estimate(self) -> tuple[float, dict[str, Any]]:
        """Computes the clustered variance with its cluster diagnostics.

        Returns:
            The variance and the method description.

        Raises:
            ValueError: If `tally` rejects the labels, or the variance is not
                finite and non-negative.
        """
        variance, count, sizes = self.tally()
        if not math.isfinite(variance) or variance < 0.0:
            raise errors.InputError(
                "clustered influence variance must be finite"
            )
        return variance, {
            "method": "clustered_centered_influence_function",
            "centered": True,
            "cluster_diagnostics": {
                "cluster_count": count,
                "cluster_sizes": sizes,
                "uncertainty_method": "clustered_centered_influence_function",
            },
        }

    def tally(self) -> tuple[float, int, list[int]]:
        """Sums the centered influence scores within clusters.

        Returns:
            The finite-sample clustered variance, the cluster count and the
            cluster sizes in first-appearance order.

        Raises:
            ValueError: If there are no labels, labels that are unhashable or
                of the wrong length, or fewer than two clusters.
        """
        if self.clusters is None:
            raise errors.InputError("clustered covariance needs cluster labels")
        members = Sample.validate(self.clusters.tolist(), len(self.influence))
        if members is None:
            raise errors.InputError("clustered covariance needs cluster labels")
        try:
            labels = tuple(dict.fromkeys(members.tolist()))
        except TypeError as error:
            raise errors.InputError(
                "cluster labels must be hashable scalar values"
            ) from error
        if len(labels) < MIN_CLUSTERS:
            raise errors.InputError(
                "clustered covariance needs at least two clusters"
            )
        sums = []
        sizes = []
        for label in labels:
            membership = members == label
            sums.append(float(numpy.sum(self.influence[membership])))
            sizes.append(int(numpy.sum(membership)))
        totals = numpy.asarray(sums, dtype=float)
        rows = len(self.influence)
        correction = (len(labels) / (len(labels) - 1)) * ((rows - 1) / rows)
        variance = float(correction * numpy.sum(totals**2) / rows**2)
        return variance, len(labels), sizes


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Projection:
    """Stacked M-estimation corrections for estimated nuisance models.

    A target estimated from ``mean(psi_i(theta, gamma)) = 0`` with a
    nuisance `gamma` solving its own ``mean(s_i(gamma)) = 0`` has the
    influence ``psi_i + A B^-1 s_i``, with ``A = mean(d psi / d gamma)`` and
    ``B = -mean(d s / d gamma)`` (Stefanski and Boos 2002, The American
    Statistician 56(1), 29-38). For a logistic propensity model `s_i` is
    ``X_i (T_i - e_i)`` and `B` the Fisher information; for a
    least-squares outcome model on one arm `s_i` is ``X_i r_i`` on that
    arm and `B` the arm's Gram matrix over all rows.

    Attributes:
        design: The nuisance design, with intercept.
    """

    design: numpy.ndarray

    def propensity(
        self,
        treatment: numpy.ndarray,
        raw: numpy.ndarray,
        clipped: numpy.ndarray,
        slope: numpy.ndarray,
    ) -> numpy.ndarray:
        """The correction for a fitted logistic propensity score.

        Args:
            treatment: 0/1 treatment of every row.
            raw: Unclipped fitted propensity of every row.
            clipped: The clipped propensity the estimator used.
            slope: Derivative of each row's score with respect to its
                (clipped) propensity.

        Returns:
            ``A I^-1 S_i`` for every row. A clipped row's propensity does
            not move with the coefficients, so it adds nothing to `A`.
        """
        design = self.design
        rows = len(treatment)
        live = clipped == raw
        spread = raw * (1.0 - raw)
        information = design.T @ (spread[:, None] * design) / rows
        sensitivity = design.T @ (slope * spread * live) / rows
        scores = design * (treatment - raw)[:, None]
        correction: numpy.ndarray = scores @ numpy.linalg.solve(
            information, sensitivity
        )
        return correction

    def outcome(
        self,
        arm: numpy.ndarray,
        residuals: numpy.ndarray,
        slope: numpy.ndarray,
    ) -> numpy.ndarray:
        """The correction for a least-squares outcome model of one arm.

        Args:
            arm: Mask of the rows the model was fitted on.
            residuals: Outcome minus the arm model's prediction.
            slope: Derivative of each row's score with respect to the arm
                model's prediction at that row.

        Returns:
            ``A B^-1 X_i r_i 1[arm]`` for every row.
        """
        design = self.design
        rows = len(arm)
        gram = design.T @ (arm[:, None] * design) / rows
        sensitivity = design.T @ slope / rows
        scores = design * (arm * residuals)[:, None]
        correction: numpy.ndarray = scores @ numpy.linalg.solve(
            gram, sensitivity
        )
        return correction

    def augmented(
        self,
        treatment: numpy.ndarray,
        values: numpy.ndarray,
        nuisance: tuple[
            numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray
        ],
    ) -> numpy.ndarray:
        """Sums the corrections of the AIPW score's three nuisance fits.

        The score ``m1 - m0 + T (y - m1) / e - (1 - T) (y - m0) / (1 - e)``
        moves with `e` by ``-T (y - m1) / e^2 - (1 - T) (y - m0) /
        (1 - e)^2``, with `m1` by ``1 - T / e`` and with `m0` by
        ``(1 - T) / (1 - e) - 1``; each slope has mean near zero when the
        other model is right (double robustness), so the corrections are
        small unless a model is misspecified.

        Args:
            treatment: 0/1 treatment of every row.
            values: Outcome of every row.
            nuisance: The unclipped and clipped propensity and the treated
                and control outcome predictions, all fitted on every row.

        Returns:
            The propensity, treated-outcome and control-outcome corrections
            added together, one per row.
        """
        raw, propensity, treated_fit, control_fit = nuisance
        treated = treatment == 1.0
        treated_residual = values - treated_fit
        control_residual = values - control_fit
        slope = (
            -treatment * treated_residual / propensity**2
            - (1.0 - treatment) * control_residual / (1.0 - propensity) ** 2
        )
        total: numpy.ndarray = (
            self.propensity(treatment, raw, propensity, slope)
            + self.outcome(
                treated, treated_residual, 1.0 - treatment / propensity
            )
            + self.outcome(
                ~treated,
                control_residual,
                (1.0 - treatment) / (1.0 - propensity) - 1.0,
            )
        )
        return total


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weighting:
    """Inverse-probability weighting of a binary treatment.

    Attributes:
        treatment: 0/1 treatment of every row.
        values: Outcome of every row.
        propensity: Clipped propensity score of every row.
    """

    treatment: numpy.ndarray
    values: numpy.ndarray
    propensity: numpy.ndarray

    def hajek(
        self,
        model: tuple[numpy.ndarray, numpy.ndarray],
        clusters: numpy.ndarray | None = None,
        covariance: CovarianceKind = "iid",
    ) -> tuple[float, float, dict[str, Any]]:
        """Computes normalized IPW means and a stacked influence variance.

        The influence adds `Projection.propensity` to the Hajek influence,
        so the estimated propensity's uncertainty is propagated.

        Args:
            model: The logistic propensity design (with intercept) and the
                unclipped fitted propensity of every row.
            clusters: Cluster label of every row, for clustered uncertainty.
            covariance: ``iid`` or ``clustered`` uncertainty.

        Returns:
            The difference of the normalized treated and control means (the
            ATE), its variance, and a dictionary with the effective sample
            size and mean of each arm and the uncertainty description.

        Raises:
            ValueError: If either arm's weights sum to a non-positive value,
                or if the variance calculation rejects its inputs.
        """
        treatment, values = self.treatment, self.values
        propensity = self.propensity
        treated_weights = treatment / propensity
        control_weights = (1.0 - treatment) / (1.0 - propensity)
        treated_denominator = float(numpy.sum(treated_weights))
        control_denominator = float(numpy.sum(control_weights))
        if treated_denominator <= 0.0 or control_denominator <= 0.0:
            raise errors.InputError(
                "ipw_ate treatment weights must have positive support"
            )
        treated_mean = float(
            numpy.sum(treated_weights * values) / treated_denominator
        )
        control_mean = float(
            numpy.sum(control_weights * values) / control_denominator
        )
        design, raw = model
        slope = (
            -treatment * (values - treated_mean) / propensity**2
            - (1.0 - treatment)
            * (values - control_mean)
            / (1.0 - propensity) ** 2
        )
        influence = (
            treated_weights * (values - treated_mean)
            - control_weights * (values - control_mean)
            + Projection(design=design).propensity(
                treatment, raw, propensity, slope
            )
        )
        variance, about = Dispersion.measure(influence, covariance, clusters)
        effective_sample_size = {
            "treated": float(
                treated_denominator**2 / numpy.sum(treated_weights**2)
            ),
            "control": float(
                control_denominator**2 / numpy.sum(control_weights**2)
            ),
        }
        return (
            treated_mean - control_mean,
            variance,
            {
                "effective_sample_size": effective_sample_size,
                "treatment_means": {
                    "treated": treated_mean,
                    "control": control_mean,
                },
                "uncertainty_method": about["method"],
                "uncertainty": about,
            },
        )

    def aipw(
        self, treated: numpy.ndarray, control: numpy.ndarray
    ) -> numpy.ndarray:
        """Returns the augmented inverse-probability-weighted score of rows.

        Args:
            treated: Predicted outcome under treatment.
            control: Predicted outcome under control.

        Returns:
            The outcome-model contrast plus the weighted residual
            corrections.
        """
        score: numpy.ndarray = (
            treated
            - control
            + self.treatment * (self.values - treated) / self.propensity
            - (1.0 - self.treatment)
            * (self.values - control)
            / (1.0 - self.propensity)
        )
        return score


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Arms:
    """The training rows of separate least-squares outcome models per arm.

    Attributes:
        design: Design matrix of the training rows, with intercept.
        values: Outcomes of the training rows.
        treated: Mask of the treated training rows.
        control: Mask of the control training rows.
    """

    design: numpy.ndarray
    values: numpy.ndarray
    treated: numpy.ndarray
    control: numpy.ndarray

    def predict(
        self, evaluation: numpy.ndarray, message: str
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Fits both arms' outcome models and predicts the evaluation rows.

        Args:
            evaluation: Design matrix of the rows to predict.
            message: Error message for an outcome design that is rank
                deficient.

        Returns:
            The predicted outcome under control and under treatment for the
            evaluation rows.

        Raises:
            ValueError: If either arm's outcome design is rank deficient.
        """
        treated_design = self.design[self.treated]
        control_design = self.design[self.control]
        if (
            numpy.linalg.matrix_rank(treated_design) != treated_design.shape[1]
            or numpy.linalg.matrix_rank(control_design)
            != control_design.shape[1]
        ):
            logger.debug("refused arm outcome design: rank deficient")
            raise errors.InputError(message)
        treated_coefficients = numpy.linalg.lstsq(
            treated_design, self.values[self.treated], rcond=None
        )[0]
        control_coefficients = numpy.linalg.lstsq(
            control_design, self.values[self.control], rcond=None
        )[0]
        return (
            evaluation @ control_coefficients,
            evaluation @ treated_coefficients,
        )
