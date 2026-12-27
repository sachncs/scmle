"""Model selection policies."""

import abc
import logging
import math
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import metrics
from scmle.contracts import tasks
from scmle.evaluation import comparison
import scmle.models.registry

logger = logging.getLogger(__name__)

SCORE_PRECISION = 12
BASELINE = "dummy"
SLACK = 1e-12


class Selector(abc.ABC):
    """Orders trials from best to worst and picks the winner.

    Attributes:
        description: Human-readable rule recorded in the evaluation report.
    """

    description: str

    @abc.abstractmethod
    def rank(
        self,
        trials: list[experiments.Trial],
        metric: metrics.Metric,
        registry: scmle.models.registry.Catalog,
    ) -> list[experiments.Trial]:
        """Orders the eligible trials best first.

        Args:
            trials: All trials, any status.
            metric: The optimized metric.
            registry: Registry used to look up model costs.

        Returns:
            Successful, eligible trials, best first.

        Raises:
            ScmleError: If no trial succeeded.
        """

    def select(
        self,
        trials: list[experiments.Trial],
        metric: metrics.Metric,
        registry: scmle.models.registry.Catalog,
    ) -> experiments.Trial:
        """Returns the best-ranked trial.

        Args:
            trials: All trials, any status.
            metric: The optimized metric.
            registry: Registry used to look up model costs.

        Returns:
            The first trial of `rank`. A run with no successful trial is
            rejected by `rank`.
        """
        return self.rank(trials, metric, registry)[0]


class Uncertainty:
    """How noise in the scores widens a tie (`Selection.uncertainty`).

    The base reads ties off the tie tolerance alone; each subclass, named
    by the setting it serves, widens them. A subclass registers itself under
    `name` when it is defined.

    Attributes:
        rule: The selection settings.
    """

    kinds: ClassVar[dict[str, type["Uncertainty"]]] = {}
    name: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Uncertainty.kinds[cls.name] = cls

    def __init__(self, rule: tasks.Selection) -> None:
        """Keeps the selection settings.

        Args:
            rule: The selection settings.
        """
        self.rule = rule

    @classmethod
    def choose(cls, rule: tasks.Selection) -> "Uncertainty":
        """Builds the handling `rule.uncertainty` names.

        Args:
            rule: The selection settings.

        Returns:
            An instance of the subclass registered under the setting.
        """
        return cls.kinds[rule.uncertainty](rule)

    def sentence(
        self,
    ) -> str:  # handled: no clause for exact ties; subclasses add one
        """Describes the handling for the evaluation report.

        Returns:
            A clause starting with `; `, or nothing for exact ties.
        """
        return ""

    def tolerance(self, best: experiments.Trial) -> float:  # noqa: ARG002 -- subclasses read the best trial
        """Returns the score gap within which a candidate ties the best.

        Args:
            best: The best-scoring trial.

        Returns:
            The configured tie tolerance.
        """
        return self.rule.tolerance

    def equivalent(
        self,
        best: experiments.Trial,  # noqa: ARG002 -- subclasses compare the trials
        other: experiments.Trial,  # noqa: ARG002 -- subclasses compare the trials
        sign: int,  # noqa: ARG002 -- subclasses orient the scores
    ) -> bool:
        """Returns whether the best trial is not credibly better than `other`.

        Args:
            best: The best-scoring trial.
            other: The trial compared with it.
            sign: 1 when larger scores are better, -1 otherwise.

        Returns:
            False: only the tolerance makes ties here.
        """
        return False


class Exact(Uncertainty):
    """Ties are read off the tie tolerance alone (`none`)."""

    name = "none"


class Standard(Uncertainty):
    """Every candidate within one standard error of the best mean ties it."""

    name = "one_standard_error"

    def sentence(self) -> str:
        """Describes the handling for the evaluation report.

        Returns:
            The one-standard-error clause.
        """
        return "; scores within one standard error of the best are ties"

    def tolerance(self, best: experiments.Trial) -> float:
        """Returns the larger of the tie tolerance and one standard error.

        Args:
            best: The best-scoring trial, whose fold deviation sets the
                standard error.

        Returns:
            The gap within which a candidate ties the best.
        """
        folds = max(len(best.folds), 1)
        return max(self.rule.tolerance, best.deviation / math.sqrt(folds))


class Posterior(Uncertainty):
    """A candidate ties the best unless the best is credibly better."""

    name = "bayesian"

    def sentence(self) -> str:
        """Describes the handling for the evaluation report.

        Returns:
            The Bayesian clause, naming the credibility.
        """
        return (
            "; candidates are ties unless the best is better with "
            f"probability >= {self.rule.credibility:g}"
        )

    def equivalent(
        self,
        best: experiments.Trial,
        other: experiments.Trial,
        sign: int,
    ) -> bool:
        """Returns whether the best trial is not credibly better than `other`.

        Only when both candidates were scored on the same number of folds
        (at least three).

        Args:
            best: The best-scoring trial.
            other: The trial compared with it.
            sign: 1 when larger scores are better, -1 otherwise.

        Returns:
            True if the Bayesian comparison finds the best trial better with
            probability below the configured confidence. False when the fold
            scores cannot be compared.
        """
        if (
            len(best.folds) != len(other.folds)
            or len(best.folds) < comparison.MIN_FOLDS
        ):
            return False
        verdict = comparison.Comparison.pair(
            [sign * s for s in best.folds],
            [sign * s for s in other.folds],
            rope=self.rule.rope,
        )
        return verdict.superior < self.rule.credibility


class Tiebreak:
    """How tied candidates are ordered (`Selection.tiebreaker`).

    A subclass registers itself under `name` when it is defined.
    """

    kinds: ClassVar[dict[str, type["Tiebreak"]]] = {}
    name: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Tiebreak.kinds[cls.name] = cls

    @classmethod
    def choose(cls, rule: tasks.Selection) -> "Tiebreak":
        """Builds the ordering `rule.tiebreaker` names.

        Args:
            rule: The selection settings.

        Returns:
            An instance of the subclass registered under the setting.
        """
        return cls.kinds[rule.tiebreaker]()

    def leading(self, trial: experiments.Trial) -> tuple[Any, ...]:  # noqa: ARG002 # handled: no leading key by default; subclasses add one
        """Returns the keys that order tied trials before the common ones.

        Args:
            trial: A tied trial.

        Returns:
            Nothing by default.
        """
        return ()

    def key(
        self,
        trial: experiments.Trial,
        registry: scmle.models.registry.Catalog,
    ) -> tuple[Any, ...]:
        """Returns the sort key of a tied trial.

        Args:
            trial: A tied trial.
            registry: Registry used to look up model costs.

        Returns:
            The leading keys, then the model cost, whether the strategy is
            not the default, the model, the strategy and the identifier.
        """
        cost = registry.get(trial.model).capabilities.cost
        plain = trial.strategy == experiments.DEFAULT_STRATEGY
        return (
            *self.leading(trial),
            cost,
            not plain,
            trial.model,
            trial.strategy,
            trial.identifier,
        )


class Simpler(Tiebreak):
    """Cheaper model families and the default strategy first."""

    name = "simpler_model"


class Steadier(Tiebreak):
    """Steadier candidates across folds first, then the simpler ones."""

    name = "lower_variance"

    def leading(self, trial: experiments.Trial) -> tuple[Any, ...]:
        """Returns the fold deviation, rounded.

        Args:
            trial: A tied trial.

        Returns:
            The trial's fold deviation, lower first.
        """
        return (round(trial.deviation, SCORE_PRECISION),)


class Averager(Selector):
    """Best mean cross-validation score, with an explicit tie policy.

    Candidates whose score is indistinguishable from the best (within
    `tie_tolerance`; with `uncertainty="one_standard_error"` within one
    standard error of the best mean; with `uncertainty="bayesian"` not
    credibly worse than the best) are ordered by the configured
    `tie_breaker`; everyone else follows by score. The dummy baseline is
    excluded whenever another model ran.

    Attributes:
        rule: The selection settings.
        uncertainty: How noise widens a tie, as `rule` names it.
        tiebreak: How tied candidates are ordered, as `rule` names it.
    """

    def __init__(self, rule: tasks.Selection | None = None) -> None:
        """Initializes the policy.

        Args:
            rule: Selection settings; defaults to the plain best-mean rule.
        """
        self.rule = rule or tasks.Selection()
        self.uncertainty = Uncertainty.choose(self.rule)
        self.tiebreak = Tiebreak.choose(self.rule)
        self.description = self.describe()

    def describe(self) -> str:
        """Describes the selection rule for the evaluation report.

        Returns:
            A sentence describing the tie tolerance, tie-breaker and
            uncertainty handling of `rule`.
        """
        tie = f"{self.rule.tolerance:g}" if self.rule.tolerance else "exact"
        return (
            f"best mean CV score; {tie} ties -> {self.rule.tiebreaker}"
            f"{self.uncertainty.sentence()}; "
            "dummy baseline excluded when other models ran"
        )

    def rank(
        self,
        trials: list[experiments.Trial],
        metric: metrics.Metric,
        registry: scmle.models.registry.Catalog,
    ) -> list[experiments.Trial]:
        """Sorts by score, resolving ties with the configured tie-breaker.

        Args:
            trials: All trials, any status.
            metric: The optimized metric.
            registry: Registry used to look up model costs; every successful
                trial's model must be registered.

        Returns:
            The successful trials (without the dummy baseline when another
            model ran): first those tied with the best, ordered by the
            tie-breaker, then the rest by score.

        Raises:
            ScmleError: If no trial succeeded.
        """
        ok = [t for t in trials if t.status is experiments.Termination.OK]
        if not ok:
            logger.debug("all %d trials failed", len(trials))
            raise errors.ScmleError(
                "all trials failed", {"errors": [t.error for t in trials]}
            )
        pool = [t for t in ok if t.model != BASELINE] or ok
        sign = 1 if metric.maximize else -1
        ordered = sorted(
            pool,
            key=lambda t: (
                -sign * round(t.score, SCORE_PRECISION),
                *self.tiebreak.key(t, registry),
            ),
        )
        best = ordered[0]
        tolerance = self.uncertainty.tolerance(best)
        tied = [
            t
            for t in ordered
            if sign * (best.score - t.score) <= tolerance + SLACK
            or self.uncertainty.equivalent(best, t, sign)
        ]
        rest = [t for t in ordered if t not in tied]
        logger.info("%d of %d candidates tie the best", len(tied), len(pool))
        return sorted(tied, key=lambda t: self.tiebreak.key(t, registry)) + rest
