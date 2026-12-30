"""What an evasion test tries to change, and the rows it perturbs.

ART is classification-centric, so an attack changes a decision: for
classification the predicted class (`Classes`); for regression, ranking,
survival, ordinal and forecasting models the thresholded decision
"prediction above the median evaluation prediction" (`Thresholded`,
plan/research/ml_testing.md section 4.2). That measures decision
robustness, not ranking or survival robustness itself, and every verdict
names the decision in its detail. `Targets` holds the evaluation rows a
test perturbs and maps bootstrap resamples onto them.
"""

import abc
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import constraints

logger = logging.getLogger(__name__)

# The fewest classes a decision tells apart.
FEWEST = 2

# Tasks whose decision is a score thresholded at its median (section 4.2).
THRESHOLDED = frozenset(
    {
        tasks.Task.REGRESSION,
        tasks.Task.SURVIVAL,
        tasks.Task.RANKING,
        tasks.Task.FORECAST,
        tasks.Task.ORDINAL,
    }
)
# Every task an evasion test defines a decision for.
DECIDED = diagnostics.CLASSIFICATION | THRESHOLDED


class Decision(abc.ABC):
    """What an attack tries to change, read through the native estimator.

    Subclasses name the tasks they decide in `kinds` and register under
    each.

    Attributes:
        kinds: The tasks the subclass decides.
        registry: Every subclass, by task.
        estimator: The fitted scmle estimator.
        space: The scaled space rows move in.
    """

    kinds: ClassVar[frozenset[tasks.Task]]
    registry: ClassVar[dict[tasks.Task, type["Decision"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each task it decides.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.kinds:
            Decision.registry[task] = cls

    def __init__(
        self, inputs: diagnostics.Input, space: constraints.Space
    ) -> None:
        """Holds the estimator and its space.

        Args:
            inputs: The fitted candidate and evaluation data.
            space: The scaled space of `inputs.features`.
        """
        self.estimator = inputs.estimator
        self.space = space

    @classmethod
    def build(cls, inputs: diagnostics.Input) -> "Decision":
        """The decision of the task, in the space of the evaluation rows.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The registered decision of `inputs.task`.

        Raises:
            InputError: When no decision is defined for the task.
        """
        kind = Decision.registry.get(inputs.task)
        if kind is None:
            logger.debug("refused: no decision for %s", inputs.task.value)
            raise errors.InputError(
                f"no evasion decision is defined for {inputs.task.value}"
            )
        return kind(inputs, constraints.Space.fit(inputs))

    @property
    @abc.abstractmethod
    def classes(self) -> int:
        """The number of decision classes.

        Returns:
            The width of `scores`.
        """

    @property
    @abc.abstractmethod
    def scored(self) -> bool:
        """Whether `scores` are probabilities rather than hard one-hots.

        Returns:
            True when a score-based attack (ZOO) can read them.
        """

    @abc.abstractmethod
    def direct(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The class scores of frame rows, read from the native estimator.

        Args:
            frame: Rows as the estimator reads them.

        Returns:
            One row of `classes` scores per input row.
        """

    @abc.abstractmethod
    def eligible(self, target: Any, clean: numpy.ndarray) -> numpy.ndarray:
        """Which evaluation rows an attack may target.

        Args:
            target: The evaluation target of the rows.
            clean: The decided class of each unperturbed row.

        Returns:
            True for a row whose robustness is measured.
        """

    @abc.abstractmethod
    def problem(self) -> str:
        """Why the estimator cannot be decided, if it cannot.

        Returns:
            The reason, or "" when the decision is well defined.
        """

    @property
    @abc.abstractmethod
    def meaning(self) -> str:
        """What the decision is, for a verdict's detail.

        Returns:
            A short description.
        """

    def scores(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """The class scores of scaled rows.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            One row of `classes` scores per input row.
        """
        return self.direct(self.space.frame(matrix))

    def labels(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """The decided class of scaled rows.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            The position of each row's top score.
        """
        return numpy.argmax(self.scores(matrix), axis=1)

    def onehot(self, picked: numpy.ndarray) -> numpy.ndarray:
        """Hard scores from class positions.

        Args:
            picked: The class position of each row.

        Returns:
            One row per position with a 1 at it.
        """
        found = numpy.zeros((len(picked), self.classes))
        found[numpy.arange(len(picked)), picked] = 1.0
        return found


class Classes(Decision):
    """The predicted class of a classifier.

    Scores are `predict_proba` when the estimator has it, else the one-hot
    of `predict`.
    """

    kinds = diagnostics.CLASSIFICATION

    @property
    def known(self) -> numpy.ndarray:
        """The estimator's classes.

        Returns:
            `classes_`, empty when the estimator does not expose it.
        """
        return numpy.asarray(getattr(self.estimator, "classes_", []))

    @property
    def classes(self) -> int:
        """The number of classes the estimator knows.

        Returns:
            The length of `classes_`.
        """
        return len(self.known)

    @property
    def scored(self) -> bool:
        """Whether the estimator gives class probabilities.

        Returns:
            True when it has `predict_proba`.
        """
        return hasattr(self.estimator, "predict_proba")

    @property
    def meaning(self) -> str:
        """What the decision is.

        Returns:
            "predicted class".
        """
        return "predicted class"

    def problem(self) -> str:
        """Why the classifier cannot be decided, if it cannot.

        Returns:
            The reason, or "".
        """
        if self.classes < FEWEST:
            return "the estimator exposes fewer than two classes_"
        return ""

    def direct(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The class probabilities, or one-hot predictions, of frame rows.

        Args:
            frame: Rows as the estimator reads them.

        Returns:
            One row of class scores per input row.
        """
        if self.scored:
            return numpy.asarray(self.estimator.predict_proba(frame), float)
        predicted = numpy.asarray(self.estimator.predict(frame))
        return self.onehot(numpy.searchsorted(self.known, predicted))

    def eligible(self, target: Any, clean: numpy.ndarray) -> numpy.ndarray:
        """The correctly classified rows: robustness of a right decision.

        Args:
            target: The evaluation target of the rows.
            clean: The predicted class position of each unperturbed row.

        Returns:
            True where the prediction equals the true label.
        """
        values = numpy.asarray(target)
        found = numpy.clip(numpy.searchsorted(self.known, values), 0, None)
        found = numpy.minimum(found, self.classes - 1)
        return (self.known[found] == values) & (found == clean)


class Thresholded(Decision):
    """A score thresholded at the median evaluation prediction.

    Attributes:
        cut: The median prediction on the clean evaluation rows.
        flat: Whether predictions are one number per row.
    """

    kinds = THRESHOLDED

    def __init__(
        self, inputs: diagnostics.Input, space: constraints.Space
    ) -> None:
        """Fixes the threshold from the clean evaluation predictions.

        Args:
            inputs: The fitted candidate and evaluation data.
            space: The scaled space.
        """
        super().__init__(inputs, space)
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        self.flat = predicted.ndim == 1
        self.cut = float(numpy.median(predicted)) if self.flat else 0.0

    @property
    def classes(self) -> int:
        """Two: at or below the threshold, and above it.

        Returns:
            2.
        """
        return 2

    @property
    def scored(self) -> bool:
        """Thresholded decisions have no probabilities.

        Returns:
            False.
        """
        return False

    @property
    def meaning(self) -> str:
        """What the decision is.

        Returns:
            A description naming the threshold rule.
        """
        return "prediction above the median evaluation prediction"

    def problem(self) -> str:
        """Why the estimator cannot be thresholded, if it cannot.

        Returns:
            The reason, or "".
        """
        if not self.flat:
            return "predictions are not one number per row"
        return ""

    def direct(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The one-hot thresholded decision of frame rows.

        Args:
            frame: Rows as the estimator reads them.

        Returns:
            One-hot rows: column 1 when the prediction exceeds `cut`.
        """
        predicted = numpy.asarray(self.estimator.predict(frame), float)
        return self.onehot((predicted.reshape(-1) > self.cut).astype(int))

    def eligible(self, target: Any, clean: numpy.ndarray) -> numpy.ndarray:  # noqa: ARG002 -- Decision.eligible
        """Every row: a thresholded decision has no true class.

        Args:
            target: The evaluation target of the rows (unused).
            clean: The decided class of each unperturbed row.

        Returns:
            True for every row.
        """
        return numpy.ones(len(clean), dtype=bool)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Targets:
    """The evaluation rows a test perturbs.

    Attributes:
        positions: Zero-based positions of the rows among the evaluation
            rows, ascending.
        matrix: The rows in the scaled space.
        clean: The decided class of each unperturbed row.
        lookup: For every evaluation row, its index in `positions` (-1
            when it is not a target).
    """

    positions: numpy.ndarray
    matrix: numpy.ndarray
    clean: numpy.ndarray
    lookup: numpy.ndarray

    def __len__(self) -> int:
        """The number of target rows.

        Returns:
            The length of `positions`.
        """
        return len(self.positions)

    @classmethod
    def pick(
        cls,
        inputs: diagnostics.Input,
        decision: Decision,
        cap: int,
        rng: numpy.random.Generator,
    ) -> Self:
        """Chooses the rows: complete, eligible, at most `cap` of them.

        Args:
            inputs: The evaluation data.
            decision: The decision perturbed.
            cap: The most rows to keep (a seeded sample beyond it).
            rng: The source of randomness.

        Returns:
            The targets: rows without a missing value whose decision is
            measured (`Decision.eligible`).
        """
        matrix = decision.space.matrix(inputs.features)
        positions = numpy.flatnonzero(~numpy.isnan(matrix).any(axis=1))
        clean = numpy.zeros(0, dtype=int)
        if positions.size:
            clean = decision.labels(matrix[positions])
            target = numpy.asarray(inputs.target)[positions]
            keep = decision.eligible(target, clean)
            positions, clean = positions[keep], clean[keep]
        if len(positions) > cap:
            chosen = numpy.sort(rng.choice(len(positions), cap, replace=False))
            positions, clean = positions[chosen], clean[chosen]
        lookup = numpy.full(len(matrix), -1)
        lookup[positions] = numpy.arange(len(positions))
        return cls(
            positions=positions,
            matrix=matrix[positions],
            clean=clean,
            lookup=lookup,
        )

    def average(
        self, values: numpy.ndarray, positions: numpy.ndarray
    ) -> float | None:
        """The mean of a per-target value over a resample of evaluation rows.

        For `probe.Interval.resample`: rows of the resample that are not
        targets are ignored, repeats count as often as drawn.

        Args:
            values: One value per target row.
            positions: The resample's evaluation row positions.

        Returns:
            The mean, None when the resample holds no target row.
        """
        index = self.lookup[positions]
        index = index[index >= 0]
        if not index.size:
            return None
        return float(numpy.mean(values[index]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Strikes:
    """What an attack did to each target row.

    Attributes:
        flipped: Whether the raw adversarial row changes the decision.
        raw: L-infinity distance of the raw row from the original.
        feasible: Whether the repaired (feasible) row changes the decision.
        distance: L-infinity distance of the repaired row.
        violations: Constraints the raw row breaks.
        rows: The repaired adversarial rows, scaled.
    """

    flipped: numpy.ndarray
    raw: numpy.ndarray
    feasible: numpy.ndarray
    distance: numpy.ndarray
    violations: numpy.ndarray
    rows: numpy.ndarray

    @classmethod
    def measure(
        cls,
        decision: Decision,
        rules: constraints.Constraints,
        original: numpy.ndarray,
        clean: numpy.ndarray,
        adversarial: numpy.ndarray,
    ) -> Self:
        """Scores adversarial rows raw and after the feasibility repair.

        Args:
            decision: The decision attacked.
            rules: The feasibility filter.
            original: The target rows, scaled.
            clean: Their unperturbed decided class.
            adversarial: What the attack returned.

        Returns:
            The strikes of the rows.
        """
        repaired = rules.repair(original, adversarial)
        return cls(
            flipped=decision.labels(adversarial) != clean,
            raw=numpy.abs(adversarial - original).max(axis=1),
            feasible=decision.labels(repaired) != clean,
            distance=numpy.abs(repaired - original).max(axis=1),
            violations=rules.violations(original, adversarial),
            rows=repaired,
        )

    @classmethod
    def join(cls, parts: Sequence["Strikes"]) -> Self:
        """Concatenates the strikes of consecutive chunks.

        Args:
            parts: Strikes in row order.

        Returns:
            One record over every row.
        """
        fields = [field.name for field in dataclasses.fields(cls)]
        return cls(
            **{
                field: numpy.concatenate([getattr(p, field) for p in parts])
                for field in fields
            }
        )

    @staticmethod
    def within(epsilon: float) -> float:
        """The largest distance that counts as inside a budget.

        Args:
            epsilon: The L-infinity budget, scaled.

        Returns:
            `epsilon` widened by the float32 slack `constraints.SLACK`.
        """
        return epsilon * (1 + constraints.SLACK) + constraints.SLACK

    def successes(self, epsilon: float) -> numpy.ndarray:
        """Feasible rows that change the decision within `epsilon`.

        Args:
            epsilon: The L-infinity budget, scaled.

        Returns:
            One flag per row.
        """
        return self.feasible & (self.distance <= self.within(epsilon))

    def summary(self, epsilon: float) -> dict[str, int | float | None]:
        """The counts a verdict reports, raw first.

        Args:
            epsilon: The L-infinity budget, scaled.

        Returns:
            Rows attacked; raw successes within `epsilon`; rows whose raw
            output broke a constraint; raw successes the filter excluded;
            feasible successes; and the median feasible distance of the
            rows whose decision changed (None when none did).
        """
        hits = self.successes(epsilon)
        rawhits = self.flipped & (self.raw <= self.within(epsilon))
        reached = self.distance[self.feasible]
        return {
            "attacked": len(hits),
            "raw": int(rawhits.sum()),
            "violating": int((self.violations > 0).sum()),
            "excluded": int((rawhits & ~hits).sum()),
            "feasible": int(hits.sum()),
            "median": float(numpy.median(reached)) if reached.size else None,
        }
