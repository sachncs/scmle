"""Fits a sustained regime contrast by cross-fitted sequential AIPW."""

import abc
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.sequential.augmentation import Augmentation
from scmle.evaluation.sequential.augmentation import Regime
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import Estimand
from scmle.evaluation.sequential.declaration import FOLDS
from scmle.evaluation.sequential.panel import Matrices
from scmle.evaluation.sequential.panel import Panel
from scmle.evaluation.sequential.report import Contrast
from scmle.evaluation.sequential.report import Diagnostics
from scmle.evaluation.sequential.report import Estimate
from scmle.evaluation.sequential.report import Estimation
from scmle.evaluation.sequential.report import Trimming
from scmle.evaluation.sequential.weighting import Logit
from scmle.evaluation.sequential.weighting import SUPPORT

logger = logging.getLogger(__name__)


class Trimmer(abc.ABC):
    """A propensity trimming rule, named by `Config.trimming`.

    Attributes:
        name: The `Config.trimming` value that selects the rule.
        rules: Each rule's class by name, registered by `__init_subclass__`.
    """

    name: ClassVar[str] = ""
    rules: ClassVar[dict[str, type["Trimmer"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a rule under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Trimmer.rules[cls.name] = cls

    @classmethod
    def of(cls, name: str) -> "Trimmer":
        """The rule `Config.trimming` names.

        Args:
            name: A value `Config` accepts for `trimming`.

        Returns:
            The rule.
        """
        return cls.rules[name]()

    @abc.abstractmethod
    def restrict(
        self, prepared: pandas.DataFrame, estimand: Estimand, policy: Config
    ) -> tuple[pandas.DataFrame, Trimming | None]:
        """Drops the subjects the rule puts outside the overlap band.

        Args:
            prepared: The prepared panel.
            estimand: Names the columns and the two regimes.
            policy: Supplies the fit and subject minimums.

        Returns:
            The kept panel and the trimming record, None when the rule
            drops nothing by construction.
        """


class Untrimmed(Trimmer):
    """The default rule: every subject is analysed."""

    name = "none"

    def restrict(
        self,
        prepared: pandas.DataFrame,
        estimand: Estimand,  # noqa: ARG002 -- Trimmer.restrict
        policy: Config,  # noqa: ARG002 -- Trimmer.restrict
    ) -> tuple[pandas.DataFrame, Trimming | None]:
        """Keeps every subject.

        Args:
            prepared: The prepared panel.
            estimand: Unused; the rule reads no column.
            policy: Unused; the rule has no bound.

        Returns:
            The panel unchanged and None.
        """
        return prepared, None


class Crump(Trimmer):
    """The Crump, Hotz, Imbens and Mitnik (2009) optimal trimming rule.

    Attributes:
        factor: The factor of their Theorem 1. Under homoskedastic outcomes
            the asymptotic variance of the weighted contrast on the
            subpopulation A is proportional to E[g | A] / P(A),
            g = 1 / (e (1 - e)); among the sets {g <= gamma}, it is least
            when gamma = 2 E[g | g <= gamma], so the optimal set keeps the
            propensities in [a, 1 - a] with 1 / (a (1 - a)) = gamma. For a
            wide spread of propensities a is near 0.1, their rule of thumb.
    """

    name = "crump"
    factor: ClassVar[float] = 2.0

    @classmethod
    def threshold(cls, propensity: numpy.ndarray) -> float:
        """The optimal trimming threshold of fitted propensities.

        Args:
            propensity: Fitted probabilities, strictly inside (0, 1).

        Returns:
            The `a` of the band `[a, 1 - a]` to keep: 0.0 when the largest
            `g = 1 / (e (1 - e))` is at most `factor` times its mean
            (nothing to trim); otherwise `1/2 - sqrt(1/4 - 1 / gamma)`,
            gamma being `factor` times the mean of the smallest k values of
            g, for the largest k whose k-th value is at most that product.
        """
        values = numpy.sort(1.0 / (propensity * (1.0 - propensity)))
        if values[-1] <= cls.factor * float(numpy.mean(values)):
            return 0.0
        means = numpy.cumsum(values) / numpy.arange(1, len(values) + 1)
        kept = numpy.flatnonzero(values <= cls.factor * means)
        gamma = cls.factor * float(means[kept[-1]])
        return 0.5 - math.sqrt(max(0.25 - 1.0 / gamma, 0.0))

    def restrict(
        self, prepared: pandas.DataFrame, estimand: Estimand, policy: Config
    ) -> tuple[pandas.DataFrame, Trimming | None]:
        """Drops the subjects outside some period's Crump band.

        Every period's denominator propensity is fitted on every subject,
        as `Stabilized.accumulate` fits it, and a subject is dropped when,
        in some period, the fitted chance of the treatment either regime
        prescribes, given that regime's earlier treatment and the subject's
        covariates, lies outside the period's band `[a, 1 - a]`
        (`threshold`, `select`). The estimation then fits again on the
        rest.

        Args:
            prepared: The prepared panel.
            estimand: Names the columns and the two regimes.
            policy: Supplies the fit and subject minimums.

        Returns:
            The kept panel and the trimming record.

        Raises:
            InputError: If fewer than `minimum_subjects` subjects are kept;
                the propensity fits raise their own.
        """
        matrices = Matrices.tabulate(prepared, estimand)
        subjects = matrices.subjects
        outside, thresholds = self.select(
            matrices,
            policy,
            (estimand.target_treatment, estimand.comparator_treatment),
        )
        dropped = {subjects[i] for i in numpy.flatnonzero(outside)}
        if len(subjects) - len(dropped) < policy.minimum_subjects:
            raise errors.InputError("propensity trimming left too few subjects")
        logger.info(
            "crump trimming dropped %d of %d subjects",
            len(dropped),
            len(subjects),
        )
        keep = ~prepared[estimand.subject].isin(dropped)
        return prepared.loc[keep].copy(), Trimming(
            rule=self.name,
            factor=self.factor,
            thresholds=thresholds,
            subjects=len(dropped),
            rows=int((~keep).sum()),
        )

    def select(
        self,
        matrices: Matrices,
        policy: Config,
        regimes: tuple[int, int],
    ) -> tuple[numpy.ndarray, tuple[float, ...]]:
        """The subjects outside the Crump band of some period's regime chance.

        In each period the denominator propensity is fitted on every
        subject and the period's band `[a, 1 - a]` is Crump's (`threshold`)
        on those fitted chances. The kept subjects are those whose chance
        of continuing each regime, the fitted propensity with the treatment
        history set to that regime's, lies inside every period's band; the
        product of a regime's chances, the inverse of its unstabilized
        weight, is then at least the product of the bands' `a` (or of their
        `1 - a` complements) over the periods.

        Evaluating the chances at the regimes' histories, not the observed
        one, keeps the rule from reading the subject's own earlier
        treatment: a band on the observed later propensity keeps treated and
        untreated subjects with different covariates and biases the
        contrast (on `worlds.regimes` panels, 0.80 against the truth 1.0).
        The kept population is defined by the covariate history alone. When
        earlier treatment does not move the time-varying covariates, as on
        `worlds.regimes` panels, it is a population fixed before treatment
        and the contrast is its causal contrast, equal to the full
        population's when the effect does not vary with those covariates.
        When earlier treatment does move them, the selection reads
        post-treatment covariates and the kept contrast is not that of a
        population fixed before treatment; the limitations say so.

        Args:
            matrices: The panel as arrays.
            policy: Supplies the fit bounds.
            regimes: The target and comparator treatment values.

        Returns:
            A flag per subject, true when some period's regime chance lies
            outside that period's band, and the band's `a` of each period in
            time order.
        """
        treatment = matrices.treatment
        outside = numpy.zeros(len(treatment), dtype=bool)
        thresholds = []
        for index in range(treatment.shape[1]):
            covariates = matrices.confound(index)
            model = Logit.fit(covariates, treatment[:, index], policy)
            threshold = self.threshold(model.probability)
            thresholds.append(threshold)
            for value in regimes:
                history = covariates.copy()
                history[:, :index] = float(value)
                chance = model.predict(history)
                outside |= (chance < threshold) | (chance > 1.0 - threshold)
        return outside, tuple(thresholds)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Stabilized:
    """The stabilized inverse-probability weights of every period.

    Attributes:
        cumulative: The untruncated cumulative weight per subject.
        periods: The diagnostics of each period, in time order.
        iterations: The numerator and denominator fit iterations of the
            final period.
        near: Per period, `weighting.Logit.overlap`'s count of the subjects
            whose fitted propensity left the declared support within its
            sampling error.
    """

    cumulative: numpy.ndarray
    periods: list[Diagnostics]
    iterations: dict[str, int]
    near: list[int]

    @classmethod
    def accumulate(cls, matrices: Matrices, policy: Config) -> "Stabilized":
        """Multiplies the stabilized weight increments of every period.

        Args:
            matrices: The panel as arrays.
            policy: The estimation policy.

        Returns:
            The cumulative weights, the period diagnostics, the final fit
            iterations and the positivity counts.

        Raises:
            InputError: If a period has fewer than `minimum_arm_rows`
                subjects in either arm; the propensity fits, the positivity
                check and `Diagnostics.record` raise their own.
        """
        treatment = matrices.treatment
        periods = matrices.periods
        cumulative = numpy.ones(len(matrices.subjects), dtype=float)
        diagnostics: list[Diagnostics] = []
        iterations: dict[str, int] = {}
        near: list[int] = []
        for index, value in enumerate(periods):
            current = treatment[:, index]
            treated = int(numpy.sum(current == 1.0))
            control = int(numpy.sum(current == 0.0))
            if min(treated, control) < policy.minimum_arm_rows:
                raise errors.InputError(
                    f"period {value!r} has insufficient treatment support"
                )
            numerator = Logit.fit(treatment[:, :index], current, policy)
            denominator = Logit.fit(matrices.confound(index), current, policy)
            near.append(denominator.overlap(value, policy.clip, len(periods)))
            above = numerator.probability / denominator.probability
            below = (1.0 - numerator.probability) / (
                1.0 - denominator.probability
            )
            cumulative *= numpy.where(current == 1.0, above, below)
            diagnostics.append(
                Diagnostics.record(
                    value,
                    (treated, control),
                    (numerator.probability, denominator.probability),
                    cumulative,
                    policy,
                )
            )
            iterations = {
                "numerator": numerator.iterations,
                "denominator": denominator.iterations,
            }
        return cls(
            cumulative=cumulative,
            periods=diagnostics,
            iterations=iterations,
            near=near,
        )


class Estimator:
    """Estimates a sustained-treatment contrast by cross-fitted AIPW.

    Attributes:
        estimand: The declared estimand.
        policy: The estimation policy; the default policy when none was
            supplied.
    """

    def __init__(
        self,
        estimand: Estimand,
        policy: Config | None = None,
    ) -> None:
        """Stores a validated estimand and bounded policy.

        Args:
            estimand: The contrast to estimate.
            policy: Estimation policy; `Config()` is used when None.

        Raises:
            TypeError: If `estimand` is not a `Estimand` or `policy` is
                neither None nor a `Config`.
        """
        if not isinstance(estimand, Estimand):
            raise errors.KindError("estimand must be Estimand")
        if policy is not None and not isinstance(policy, Config):
            raise errors.KindError("policy must be Config")
        self.estimand = estimand
        self.policy = policy or Config()

    def fit(self, frame: pandas.DataFrame) -> Estimation:
        """Fits the propensities, the outcome models and the regime contrast.

        Args:
            frame: Balanced long-format panel with one row per subject and
                period.

        Returns:
            The regime means, their contrast, per-period diagnostics, and
            accounting for the run.

        Raises:
            InputError: If a period has fewer than `minimum_arm_rows`
                subjects in either arm or its effective sample size is
                below the policy minimum.  Invalid panels, failed
                propensity or outcome fits, positivity violations beyond
                the propensity fit's sampling error, unsupported regimes,
                and a trimming that leaves too few subjects raise
                `InputError` from the classes that check them.
        """
        supplied = Panel(frame=frame, estimand=self.estimand)
        prepared, dropped, received, removed = supplied.prepare(self.policy)
        prepared, trimmed = Trimmer.of(self.policy.trimming).restrict(
            prepared, self.estimand, self.policy
        )
        if trimmed is not None:
            dropped += trimmed.rows
            removed += trimmed.subjects
        fingerprint = supplied.imprint()
        matrices = Matrices.tabulate(prepared, self.estimand)
        logger.info(
            "sequential estimation of %d subjects over %d periods",
            len(matrices.subjects),
            len(matrices.periods),
        )
        critical = float(stats.norm.ppf(0.5 + self.policy.confidence / 2.0))
        weights = Stabilized.accumulate(matrices, self.policy)
        regimes, covariance, reference = self.compare(
            matrices, weights.cumulative, critical
        )
        return Estimation(
            estimand=self.estimand,
            policy=self.policy,
            periods=tuple(weights.periods),
            regimes=regimes,
            contrast=Contrast.difference(regimes, covariance, critical),
            covariance=tuple(
                tuple(float(value) for value in row) for row in covariance
            ),
            rows=Counts(
                received=len(frame), used=len(prepared), dropped=dropped
            ),
            subjects=Counts(
                received=received,
                used=len(matrices.subjects),
                dropped=removed,
            ),
            diagnostics=self.summarize(
                weights, len(matrices.subjects), trimmed
            ),
            limitations=self.qualify(removed, trimmed),
            reference=reference,
            digests={"frame": fingerprint},
        )

    def compare(
        self,
        matrices: Matrices,
        cumulative: numpy.ndarray,
        critical: float,
    ) -> tuple[tuple[Estimate, Estimate], numpy.ndarray, Mapping[str, Any]]:
        """Estimates both regime means by cross-fitted augmentation.

        Args:
            matrices: The panel as arrays.
            cumulative: The untruncated full-sample stabilized weight per
                subject, from `Stabilized.accumulate`; its capped sum and
                effective sample size over each regime's followers are
                reported and checked (`report.Estimate.average`).
            critical: Normal quantile of the confidence level.

        Returns:
            The target and comparator regime estimates
            (`augmentation.Augmentation.augment`), the 2 by 2 covariance of
            their means (the cross product of the subjects' influence
            values), and the independent recomputation
            (`augmentation.Augmentation.audit`).
        """
        treatment = matrices.treatment
        outcome = matrices.outcome[:, -1]
        capped = numpy.minimum(cumulative, self.policy.weight)
        folds = self.policy.partition(len(outcome))
        values = (
            self.estimand.target_treatment,
            self.estimand.comparator_treatment,
        )
        regimes = []
        parts = []
        for value in values:
            regime = Regime(
                matrices=matrices, policy=self.policy, value=value, folds=folds
            )
            weighted = Estimate.average(
                regime.name(),
                value,
                numpy.all(treatment == value, axis=1),
                capped,
                outcome,
                self.policy,
                critical,
            )
            part = Augmentation.augment(regime)
            error = math.sqrt(float(numpy.sum(part.influence**2)))
            regimes.append(
                dataclasses.replace(
                    weighted,
                    estimate=part.estimate,
                    standard_error=error,
                    interval=(
                        part.estimate - critical * error,
                        part.estimate + critical * error,
                    ),
                )
            )
            parts.append(part)
        influence = numpy.column_stack([part.influence for part in parts])
        target, comparator = regimes
        reference = Augmentation.audit(
            (parts[0], parts[1]), (target, comparator), self.policy.reference
        )
        return (target, comparator), influence.T @ influence, reference

    def summarize(
        self,
        weights: Stabilized,
        subjects: int,
        trimmed: Trimming | None,
    ) -> Mapping[str, Any]:
        """Describes the method, the fit and the weights of a run.

        Args:
            weights: The stabilized weights, their period diagnostics, the
                final fit iterations and the positivity counts.
            subjects: Number of subjects analysed.
            trimmed: The trimming record; None when no trimming rule ran.

        Returns:
            The diagnostics document of the estimation, with `trimming` only
            when a trimming rule ran.
        """
        policy = self.policy
        periods = len(weights.periods)
        described = {
            "method": "cross_fitted_sequential_aipw",
            "propensity_model": "deterministic_newton_logistic_with_ridge",
            "outcome_model": "least_squares_on_covariate_history",
            "cross_fitting": {"folds": FOLDS, "seed": policy.seed},
            "positivity": {
                "clip": policy.clip,
                "level": SUPPORT,
                "outside_within_error": list(weights.near),
            },
            "period_count": periods,
            "subject_count": subjects,
            "regime_history": {
                "target": [self.estimand.target_treatment] * periods,
                "comparator": [self.estimand.comparator_treatment] * periods,
            },
            "weight_truncation": {
                "maximum_weight": policy.weight,
                "fraction_truncated_final": weights.periods[-1].truncated,
            },
            "periods": [item.encode() for item in weights.periods],
            "fit_iterations_final_period": weights.iterations,
            "time_ordering": "strictly_increasing_with_complete_follow_up",
        }
        if trimmed is not None:
            described["trimming"] = dataclasses.asdict(trimmed)
        return described

    def qualify(
        self, dropped: int, trimmed: Trimming | None = None
    ) -> Mapping[str, Any]:
        """States what the sequential estimate does not cover.

        Args:
            dropped: Subjects removed by the missingness policy and, when a
                trimming rule ran, by it.
            trimmed: The trimming record; None when no trimming rule ran.

        Returns:
            The limitations document of the estimation, with `trimming` only
            when a trimming rule ran.
        """
        stated = {
            "regimes": (
                "static always-treated versus always-control histories only"
            ),
            "missingness": {
                "policy": self.policy.missingness,
                "subjects_dropped": dropped,
                "message": (
                    "Complete-case deletion is not a missing-at-random "
                    "proof; "
                    "the declared assumptions must cover missingness."
                ),
            },
            "truncation": (
                "Hard cumulative-weight truncation trades variance for "
                "bias; "
                "the cap is recorded in policy and diagnostics."
            ),
            "uncertainty": (
                "The regime means are cross-fitted augmented inverse "
                "probability weighted (doubly robust) means: an outcome model "
                "per period, fitted by least squares on the covariate history "
                "of the subjects following the regime, corrected by the "
                "weighted residuals of the next period's model (Bang and "
                "Robins 2005). Intervals are Wald intervals from the variance "
                "of the influence function, which propagates the estimation "
                "of the propensity and outcome models when both are correctly "
                "specified; the weight cap and any trimming rule's kept "
                "subjects are treated as fixed."
            ),
            "positivity": (
                "A period is refused only when some subject's fitted "
                "propensity lies outside the declared support beyond its "
                "simultaneous sampling error; fitted propensities outside the "
                "support within that error are kept, their weights capped, "
                "and counted in the diagnostics."
            ),
            "unsupported": (
                "Dynamic regimes, intermittent follow-up, continuous "
                "treatment, flexible (non-linear) outcome models, and "
                "marginal structural model contrasts are outside this "
                "bounded contract."
            ),
        }
        if trimmed is not None:
            stated["trimming"] = trimmed.limitation()
        return stated
