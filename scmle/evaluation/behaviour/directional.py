"""Directional expectations: declared monotone features steer the score (B2).

For each feature with a declared direction (+1 the score must not fall as
the feature rises, -1 it must not rise), `Monotonicity` sweeps the feature
over a grid of its evaluation quantiles on a seeded sample of rows (an ICE
sweep) and counts the row-feature curves with an adverse step beyond a
tolerance (plan/research/ml_testing.md section 2.2, B2). The directions
come from the feature plan (`Blueprint.monotonic`, the constraints the
learner was given) unless the probe is built with its own.

`Response` is the score swept, by task: the positive-class probability of
a binary classifier, the value of a regressor.
"""

import abc
from collections.abc import Mapping
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Fewest distinct grid values a sweep needs: one step between two points.
MINIMUM = 2


class Response(abc.ABC):
    """The score a direction is declared on, for a task type.

    Every subclass names its tasks in `kinds` and registers under each.

    Attributes:
        kinds: The tasks the subclass scores.
        registry: Every subclass, by task.
    """

    kinds: ClassVar[frozenset[tasks.Task]]
    registry: ClassVar[dict[tasks.Task, type["Response"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each of its tasks.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for kind in cls.kinds:
            Response.registry[kind] = cls

    @classmethod
    def covered(cls) -> frozenset[tasks.Task]:
        """The tasks some subclass scores.

        Returns:
            Every registered task.
        """
        return frozenset(Response.registry)

    @classmethod
    def build(cls, task: tasks.Task) -> "Response":
        """The score of a task.

        Args:
            task: The task type (one of `covered`).

        Returns:
            An instance of the subclass registered for the task.
        """
        return Response.registry[task]()

    def supports(self, estimator: Any) -> bool:  # noqa: ARG002 -- overridden
        """Whether a model gives this score.

        Args:
            estimator: The fitted model.

        Returns:
            True: most scores come from `predict`, which every model has.
        """
        return True

    @abc.abstractmethod
    def score(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The score of each row.

        Args:
            estimator: The fitted model.
            frame: Rows to score.

        Returns:
            One float per row.
        """


class Probability(Response):
    """A binary classifier's probability of the positive class."""

    kinds = diagnostics.BINARY_ONLY

    def supports(self, estimator: Any) -> bool:
        """Whether the classifier gives probabilities.

        Args:
            estimator: The fitted classifier.

        Returns:
            True when it has `predict_proba`.
        """
        return hasattr(estimator, "predict_proba")

    def score(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The positive-class probability.

        Args:
            estimator: The fitted binary classifier.
            frame: Rows to score.

        Returns:
            The second column of `predict_proba`.
        """
        return numpy.asarray(estimator.predict_proba(frame), dtype=float)[:, 1]


class Level(Response):
    """A regressor's predicted value."""

    kinds = diagnostics.REGRESSION_ONLY

    def score(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The predicted value.

        Args:
            estimator: The fitted regressor.
            frame: Rows to score.

        Returns:
            The predictions as floats.
        """
        return numpy.asarray(estimator.predict(frame), dtype=float)


class Monotonicity(probe.Probe):
    """B2: the score must follow every declared monotone direction.

    Catalogue id B2 of plan/research/ml_testing.md section 2.2, after
    CheckList's directional expectation tests [5]. Each sampled row's
    curve over a declared feature's grid is one case; it violates when a
    step goes against the direction by more than `tolerance` standard
    deviations of the evaluation scores. The research fails a model when
    the violation rate's Clopper-Pearson lower bound is above 0 and the
    largest violation exceeds the tolerance; counting only violations
    beyond the tolerance makes these one rule: the `violations` ceiling of
    0 is breached by a single violating curve. A learner fitted under the
    same monotone constraints gives exactly none.

    Attributes:
        violations: Ceiling on the share of violating curves, 0 (the
            research's rule; a deterministic check given the sample).
        tolerance: Adverse step, in standard deviations of the evaluation
            scores, allowed before a curve violates, 0.01: far above
            floating-point noise (1e-12) and a hundredth of the score's
            spread, so a reversal that moves a score by a visible amount
            is never excused.
        sample: Rows swept, 100: with no violation the violation rate's
            exact upper bound per feature is then 0.036, and the sweep
            costs `steps` predictions per row.
        steps: Grid points per feature, 10, at the 5th to 95th
            percentiles of its evaluation values, so the sweep stays inside
            the data the model saw.
        directions: Declared directions overriding the feature plan's.
    """

    name = "monotonicity"
    ids = ("B2",)
    axis = verdict.Axis.BEHAVIOUR
    cost = verdict.Cost.CHEAP
    citations = ("[5]",)
    tasks = Response.covered()
    passes = 3.0
    violations: ClassVar[float] = 0.0
    tolerance: ClassVar[float] = 0.01
    sample: ClassVar[int] = 100
    steps: ClassVar[int] = 10

    def __init__(self, directions: Mapping[str, int] | None = None) -> None:
        """Stores declared directions, if any.

        Args:
            directions: Feature to +1 (non-decreasing) or -1
                (non-increasing); None reads the feature plan's.
        """
        self.directions = None if directions is None else dict(directions)

    def declared(self, inputs: diagnostics.Input) -> dict[str, int]:
        """The directions to check.

        Args:
            inputs: The evaluation rows and their feature plan.

        Returns:
            This probe's directions, else the plan's monotone constraints.
        """
        if self.directions is not None:
            return self.directions
        return dict(inputs.plan.monotonic)

    def sweep(
        self,
        inputs: diagnostics.Input,
        response: Response,
        picked: numpy.ndarray,
        column: str,
    ) -> numpy.ndarray | None:
        """The ICE curves of one feature.

        Args:
            inputs: The fitted model and evaluation rows.
            response: The task's score.
            picked: Positions of the sampled rows.
            column: The feature swept.

        Returns:
            One row of scores per sampled row, one column per grid point;
            None when the feature takes fewer than two grid values.
        """
        values = pandas.to_numeric(inputs.features[column], errors="coerce")
        levels = numpy.linspace(0.05, 0.95, self.steps)
        grid = numpy.unique(numpy.nanquantile(values.to_numpy(), levels))
        if len(grid) < MINIMUM:
            return None
        frame = inputs.features.iloc[numpy.repeat(picked, len(grid))].copy()
        frame[column] = numpy.tile(grid, len(picked))
        scores = response.score(inputs.estimator, frame)
        return scores.reshape(len(picked), len(grid))

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Sweeps every declared feature and counts violating curves.

        Args:
            inputs: The fitted model and evaluation rows.

        Returns:
            The verdict against `violations`; unassessable without declared
            directions, with a malformed one, or for a classifier without
            probabilities; truncated when the deadline
            cuts the sweeps short.
        """
        directions = self.declared(inputs)
        if not directions:
            return self.refuse("no monotone directions declared")
        malformed = sorted(
            column
            for column, sign in directions.items()
            if column not in inputs.features or sign not in (1, -1)
        )
        if malformed:
            return self.refuse(
                f"directions not +1 or -1 on a feature: {malformed}"
            )
        response = Response.build(inputs.task)
        if not response.supports(inputs.estimator):
            return self.refuse("the classifier gives no probabilities to sweep")
        scale = float(
            numpy.std(response.score(inputs.estimator, inputs.features))
        )
        allowed = self.tolerance * (scale or 1.0)
        rng = numpy.random.default_rng(inputs.seed)
        rows = len(inputs.features)
        picked = numpy.sort(
            rng.choice(rows, min(self.sample, rows), replace=False)
        )
        found: dict[str, Mapping[str, object]] = {}
        count = trials = 0
        for done, (column, sign) in enumerate(sorted(directions.items())):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(directions),
                statistic=count / trials if trials else None,
                detail={"features": found},
            )
            if cut is not None:
                return cut
            curves = self.sweep(inputs, response, picked, column)
            if curves is None:
                found[column] = {"flat": True}
                continue
            adverse = numpy.max(-sign * numpy.diff(curves, axis=1), axis=1)
            bad = adverse > allowed
            count += int(bad.sum())
            trials += len(picked)
            found[column] = {
                "violating": int(bad.sum()),
                "curves": len(picked),
                "largest": max(0.0, float(adverse.max()) / (scale or 1.0)),
            }
        detail = {"features": found, "steps": self.steps, "scale": scale}
        if trials == 0:
            return self.refuse("every declared feature is constant", detail)
        logger.info("monotonicity: %d of %d curves violate", count, trials)
        return self.decide(
            probe.Interval.exact(count, trials),
            verdict.Ceiling(name="violations", value=self.violations),
            detail,
        )
