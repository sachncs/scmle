"""Split-conformal uncertainty: prediction intervals and sets with coverage.

Given out-of-sample errors of a model on data it was not trained on, the
finite-sample quantile of those errors yields a margin such that a new
exchangeable row falls inside it with at least the requested probability.
Regression gets an interval around the prediction; classification gets the
set of labels whose probability is not too low. The calibrator keeps the
scores themselves, so any coverage level can be asked for later.

Besides the pooled margin, a classification calibrator keeps the scores of
each true class so that sets can be class-conditional (Mondrian): the margin
for class `k` comes from the calibration rows of class `k` only, so coverage
holds within each class given exchangeability inside the class. A class with
too few calibration rows gets an infinite margin, which puts the label in
every set; the report of that is the caller's duty (`scarce`).
`Weighted.quantile` is the weighted conformal quantile for covariate shift
with a known or estimated likelihood ratio (Tibshirani, Barber, Candes and
Ramdas, arXiv:1904.06019). `Plus.bounds` is the CV+ interval of Barber,
Candes, Ramdas and Tibshirani (arXiv:1905.02928) from stored fold models. Both
papers were read on 2026-11-05. Weighted conformal (their Corollary 1) gives
coverage at least `1 - alpha` under covariate shift when the weights are the
exact likelihood ratio `dP_test(x) / dP_train(x)` (or proportional to it), with
the test point's mass at plus infinity as here; label shift or an estimated
ratio is not covered by that statement. CV+ (Theorem 4) guarantees coverage
at least `1 - 2 alpha - min(2 (1 - 1/K) / (n/K + 1), (1 - K/n) / (K + 1))`,
hence at least `1 - 2 alpha - sqrt(2/n)`, for exchangeable data and an
algorithm that treats training points symmetrically; the paper constructs
examples showing the factor 2 cannot be removed for the jackknife+ without
further assumptions, and "near `1 - alpha`" is its empirical expectation, not
a theorem. The measured coverage in
`benchmarks/qualification/uncertainty_certify.py` is what this package relies
on.
"""

import abc
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_CALIBRATION_ROWS = 20
DEFAULT_COVERAGE = 0.9


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weighted:
    """Calibration scores with their covariate-shift weights.

    Calibration point `i` carries mass `w_i / (sum w + w_test)` and the
    test point carries `w_test / (sum w + w_test)` at plus infinity. A
    quantile is the smallest score whose cumulative mass reaches
    `coverage`.

    Attributes:
        scores: Nonconformity scores on held-out rows.
        weights: Likelihood ratios (target over calibration density) of
            those rows; non-negative.
        coverage: Desired coverage in (0, 1).
    """

    scores: numpy.ndarray
    weights: numpy.ndarray
    coverage: float

    def arrays(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The scores and weights as float arrays, checked.

        Returns:
            The scores and the weights.

        Raises:
            InputError: On a length mismatch or a negative weight.
        """
        values = numpy.asarray(self.scores, dtype=float)
        mass = numpy.asarray(self.weights, dtype=float)
        if len(values) != len(mass):
            logger.debug(
                "refused: %d scores, %d weights", len(values), len(mass)
            )
            raise errors.InputError(
                "scores and weights must have the same length"
            )
        if (mass < 0).any():
            logger.debug("refused: a negative calibration weight")
            raise errors.InputError("weights must be non-negative")
        return values, mass

    def quantile(self, ratio: float) -> float:
        """Weighted conformal quantile for one test point.

        Args:
            ratio: The likelihood ratio at the test point.

        Returns:
            The weighted quantile; infinity when the calibration mass cannot
            reach `coverage` or when the total mass, test weight included,
            is not positive.

        Raises:
            InputError: On a length mismatch or a negative weight.
        """
        values, mass = self.arrays()
        if ratio < 0:
            logger.debug("refused: a negative test weight")
            raise errors.InputError("weights must be non-negative")
        total = float(mass.sum()) + float(ratio)
        if total <= 0:
            return math.inf
        order = numpy.argsort(values, kind="stable")
        cumulative = numpy.cumsum(mass[order]) / total
        reached = numpy.flatnonzero(cumulative >= self.coverage - 1e-12)
        if reached.size == 0:
            return math.inf
        return float(values[order][reached[0]])

    def quantiles(self, ratios: numpy.ndarray) -> numpy.ndarray:
        """`quantile` for many test weights at once.

        Equal to calling `quantile` once per test weight (the tests check
        this), except when every calibration weight and the test weight are
        zero: `quantile` then gives infinity, this method the smallest
        score. It sorts the calibration scores a single time.

        Args:
            ratios: Likelihood ratios at the test points; non-negative.

        Returns:
            One margin per test weight: the weighted quantile, or infinity
            where the calibration mass cannot reach `coverage`.

        Raises:
            InputError: If the scores and weights differ in length, or any
                weight is negative.
        """
        values, mass = self.arrays()
        ratios = numpy.asarray(ratios, dtype=float)
        if (ratios < 0).any():
            logger.debug("refused: a negative test weight")
            raise errors.InputError("weights must be non-negative")
        order = numpy.argsort(values, kind="stable")
        ordered = values[order]
        cumulative = numpy.cumsum(mass[order])
        needed = self.coverage * (cumulative[-1] + ratios) - 1e-12 * (
            cumulative[-1] + ratios
        )
        position = numpy.searchsorted(cumulative, needed, side="left")
        margins = numpy.full(len(ratios), math.inf)
        reachable = position < len(ordered)
        margins[reachable] = ordered[position[reachable]]
        return margins


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plus:
    """The folds and residuals of the calibration rows behind CV+.

    Attributes:
        folds: Fold index (0..K-1) of each of the `n` calibration rows.
        residuals: Absolute out-of-fold error of each calibration row.
    """

    folds: numpy.ndarray
    residuals: numpy.ndarray

    def bounds(
        self,
        predictions: numpy.ndarray,
        coverage: float = DEFAULT_COVERAGE,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """CV+ prediction intervals from the predictions of the K models.

        With `a = 1 - coverage`, the upper limit is the
        `ceil((1 - a) * (n + 1))`-th smallest of `mu_{k(i)}(x) + R_i` and
        the lower limit is the `floor(a * (n + 1))`-th smallest of
        `mu_{k(i)}(x) - R_i`, where `mu_k` was fit without fold `k`, `k(i)`
        is the fold of calibration row `i` and `R_i` its absolute
        out-of-fold error. A rank outside `1..n` gives an unbounded side.

        Args:
            predictions: `(rows, K)` predictions of each fold model.
            coverage: Desired coverage in (0, 1).

        Returns:
            Lower and upper limits, one per prediction row.

        Raises:
            InputError: If `coverage` is not strictly between 0 and 1,
                `folds` and `residuals` differ in length, or a fold index
                lies outside `0 .. K-1`.
        """
        if not 0.0 < coverage < 1.0:
            logger.debug("refused: coverage %s", coverage)
            raise errors.InputError(
                "coverage must lie strictly between 0 and 1"
            )
        guesses = numpy.atleast_2d(numpy.asarray(predictions, dtype=float))
        folds = numpy.asarray(self.folds, dtype=int)
        residuals = numpy.asarray(self.residuals, dtype=float)
        if len(folds) != len(residuals):
            logger.debug(
                "refused: %d folds, %d residuals", len(folds), len(residuals)
            )
            raise errors.InputError(
                "folds and residuals must have equal length"
            )
        if folds.size and (folds.min() < 0 or folds.max() >= guesses.shape[1]):
            logger.debug("refused: a fold without a model")
            raise errors.InputError("a row names a fold without a model")
        count = len(residuals)
        centres = guesses[:, folds]
        top = math.ceil(coverage * (count + 1))
        bottom = math.floor((1.0 - coverage) * (count + 1))
        rows = len(guesses)
        upper = numpy.full(rows, math.inf)
        lower = numpy.full(rows, -math.inf)
        if 1 <= top <= count:
            upper = numpy.sort(centres + residuals, axis=1)[:, top - 1]
        if 1 <= bottom <= count:
            lower = numpy.sort(centres - residuals, axis=1)[:, bottom - 1]
        return lower, upper


@dataclasses.dataclass(frozen=True, kw_only=True)
class Calibrator(abc.ABC):
    """Calibration scores for intervals (regression) or sets (classification).

    Each kind is a subclass, registered by its `kind` through
    `__init_subclass__` so that `decode` rebuilds the stored kind.

    Attributes:
        scores: Nonconformity scores of held-out rows: absolute errors
            (regression) or one minus the probability of the true class
            (classification).
        kind: `regression` or `classification`, set by the subclass.
        current: The one schema version the kinds read and write.
        registry: The subclass of each kind.
    """

    current: ClassVar[int] = 2
    kind: ClassVar[str]
    registry: ClassVar[dict[str, type["Calibrator"]]] = {}

    scores: tuple[float, ...]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its kind.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Calibrator.registry[cls.kind] = cls

    @staticmethod
    def cutoff(scores: numpy.ndarray, coverage: float) -> float:
        """Conformal quantile of nonconformity scores.

        Args:
            scores: Nonconformity scores on held-out rows.
            coverage: Desired coverage in (0, 1).

        Returns:
            The smallest score such that at least `coverage` of new rows are
            expected to score no higher. Infinity when there are too few
            scores for the requested coverage.
        """
        count = len(scores)
        rank = math.ceil((count + 1) * coverage)
        if rank > count:
            return math.inf
        return float(numpy.sort(scores)[rank - 1])

    @staticmethod
    def checked(scores: numpy.ndarray) -> tuple[float, ...]:
        """Validates calibration input and freezes it.

        Args:
            scores: Nonconformity scores.

        Returns:
            The scores as a tuple of floats.

        Raises:
            InputError: If there are fewer than `MIN_CALIBRATION_ROWS`
                scores.
        """
        if len(scores) < MIN_CALIBRATION_ROWS:
            logger.debug("refused: %d calibration rows", len(scores))
            raise errors.InputError(
                f"need at least {MIN_CALIBRATION_ROWS} calibration rows"
            )
        return tuple(float(s) for s in scores)

    @staticmethod
    def representatives(
        entities: Sequence[Any], rng: numpy.random.Generator
    ) -> list[int]:
        """Positions of one random row of each entity, in entity order.

        For a new entity the exchangeable unit is the entity, not the row:
        rows of one entity share a random effect, so pooling them overstates
        how many independent scores there are. Taking one row per entity
        gives scores that are exchangeable with the score of a new entity
        (the coverage certification measures it).

        Args:
            entities: Entity label of each calibration row.
            rng: Source of the choice.

        Returns:
            Positions into `entities`, one per distinct entity, ordered by
            the entity's first appearance.
        """
        positions: dict[Any, list[int]] = {}
        for index, entity in enumerate(entities):
            positions.setdefault(entity, []).append(index)
        return [
            int(rows[int(rng.integers(len(rows)))])
            for rows in positions.values()
        ]

    @staticmethod
    def require(coverage: float) -> None:
        """Refuses a coverage outside (0, 1).

        Args:
            coverage: Desired coverage.

        Raises:
            InputError: If coverage is not strictly between 0 and 1.
        """
        if not 0.0 < coverage < 1.0:
            logger.debug("refused: coverage %s", coverage)
            raise errors.InputError(
                "coverage must lie strictly between 0 and 1"
            )

    def margin(self, coverage: float = DEFAULT_COVERAGE) -> float:
        """The margin guaranteeing `coverage` for exchangeable new rows.

        Args:
            coverage: Desired coverage, strictly between 0 and 1.

        Returns:
            The finite-sample quantile of the pooled scores; infinity when
            there are too few scores for `coverage`.

        Raises:
            InputError: If coverage is not strictly between 0 and 1.
        """
        self.require(coverage)
        return self.cutoff(numpy.asarray(self.scores), coverage)

    @abc.abstractmethod
    def conformity(
        self, bundle: Any, features: Any, target: Any
    ) -> numpy.ndarray:
        """Nonconformity scores of new rows, the kind this calibrator stores.

        Args:
            bundle: A model bundle whose model scores `features`.
            features: The new rows.
            target: True targets of the new rows.

        Returns:
            One score per row.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def extras(self) -> dict[str, Any]:
        """The stored fields beyond the kind and the pooled scores.

        Returns:
            The `classes` and per-class `conditional` scores, as lists.
        """
        raise NotImplementedError

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping at the current version.

        Returns:
            The schema version, kind, scores, classes and per-class scores,
            with tuples as lists.
        """
        return {
            records.KEY: self.current,
            "kind": self.kind,
            "scores": list(self.scores),
            **self.extras(),
        }

    @classmethod
    @abc.abstractmethod
    def restore(cls, layout: dict[str, Any]) -> Self:
        """Rebuilds a calibrator of this kind from its stored fields.

        Args:
            layout: The stored record without its version key.

        Returns:
            The rebuilt calibrator.
        """
        raise NotImplementedError

    @classmethod
    def decode(cls, record: dict[str, Any]) -> "Calibrator":
        """Rebuilds a calibrator from `encode` output.

        Args:
            record: A mapping with `kind`, `scores`, `classes` and
                `conditional`.

        Returns:
            The rebuilt calibrator of the stored kind.

        Raises:
            InputError: If the stored version is not the current one or the
                kind is unknown.
        """
        layout = records.Version(cls.current, "conformal calibrator").strip(
            record
        )
        kind = Calibrator.registry.get(layout["kind"])
        if kind is None:
            logger.debug("refused: unknown calibrator kind")
            raise errors.InputError("unknown conformal calibrator kind")
        return kind.restore(layout)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Regression(Calibrator):
    """Absolute-error scores for prediction intervals around a regression."""

    kind: ClassVar[str] = "regression"

    @classmethod
    def calibrate(
        cls, observed: Sequence[float], predicted: Sequence[float]
    ) -> Self:
        """Calibrates from out-of-sample predictions.

        Fewer than `MIN_CALIBRATION_ROWS` rows are rejected by `checked`
        with an `InputError`.

        Args:
            observed: True values of held-out rows.
            predicted: Out-of-sample predictions for the same rows.

        Returns:
            A regression calibrator whose scores are the absolute errors.
        """
        misses = numpy.abs(numpy.asarray(observed) - numpy.asarray(predicted))
        return cls(scores=cls.checked(misses))

    def interval(
        self,
        predictions: Sequence[float] | numpy.ndarray,
        coverage: float = DEFAULT_COVERAGE,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Prediction intervals for a regression model.

        Args:
            predictions: Point predictions.
            coverage: Desired coverage in (0, 1).

        Returns:
            The lower and upper limits: each prediction minus and plus the
            margin.

        Raises:
            InputError: For a coverage not strictly between 0 and 1.
        """
        values = numpy.asarray(predictions, dtype=float)
        margin = self.margin(coverage)
        return values - margin, values + margin

    def reweight(
        self,
        predictions: Sequence[float] | numpy.ndarray,
        calibration: Sequence[float] | numpy.ndarray,
        weights: Sequence[float] | numpy.ndarray,
        coverage: float = DEFAULT_COVERAGE,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Intervals under covariate shift (weighted conformal).

        Args:
            predictions: Point predictions at the test rows.
            calibration: Likelihood ratios of the calibration rows, in the
                order the scores were stored.
            weights: Likelihood ratios of the test rows.
            coverage: Desired coverage in (0, 1).

        Returns:
            The lower and upper limits: each prediction minus and plus its
            own weighted margin (infinite where the calibration mass cannot
            reach `coverage`).

        Raises:
            InputError: If `predictions` and `weights` or the scores and
                `calibration` differ in length, or if a weight is negative.
        """
        values = numpy.asarray(predictions, dtype=float)
        ratios = numpy.asarray(weights, dtype=float)
        if len(values) != len(ratios):
            logger.debug(
                "refused: %d predictions, %d weights", len(values), len(ratios)
            )
            raise errors.InputError(
                "predictions and test weights differ in length"
            )
        margins = Weighted(
            scores=numpy.asarray(self.scores),
            weights=numpy.asarray(calibration),
            coverage=coverage,
        ).quantiles(ratios)
        return values - margins, values + margins

    def conformity(
        self, bundle: Any, features: Any, target: Any
    ) -> numpy.ndarray:
        """Absolute errors of the bundle's point predictions on new rows.

        Args:
            bundle: A model bundle whose model scores `features`.
            features: The new rows.
            target: True targets of the new rows.

        Returns:
            One absolute error per row.
        """
        band = bundle.predict_interval(
            features, coverage=DEFAULT_COVERAGE, method="residual"
        )
        residuals: numpy.ndarray = numpy.abs(
            numpy.asarray(target, dtype=float)
            - band["prediction"].to_numpy(dtype=float)
        )
        return residuals

    def extras(self) -> dict[str, Any]:
        """The stored fields beyond the kind and the pooled scores.

        Returns:
            Empty `classes` and `conditional` lists.
        """
        return {"classes": [], "conditional": []}

    @classmethod
    def restore(cls, layout: dict[str, Any]) -> Self:
        """Rebuilds a regression calibrator from its stored fields.

        Args:
            layout: The stored record without its version key.

        Returns:
            The rebuilt calibrator.
        """
        return cls(scores=tuple(layout["scores"]))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Classification(Calibrator):
    """Scores for prediction sets, pooled and grouped by true class.

    Attributes:
        classes: Class labels, in probability-column order.
        conditional: The scores of the rows whose true class is
            `classes[k]`, one tuple per class.
    """

    kind: ClassVar[str] = "classification"

    classes: tuple[Any, ...] = ()
    conditional: tuple[tuple[float, ...], ...] = ()

    @classmethod
    def classify(
        cls,
        labels: Sequence[Any],
        probabilities: numpy.ndarray,
        classes: Sequence[Any],
    ) -> Self:
        """Calibrates from out-of-sample class probabilities.

        Args:
            labels: True labels of held-out rows.
            probabilities: Out-of-sample probabilities, one column per class.
            classes: Class labels in column order.

        Returns:
            A classification calibrator holding the pooled scores (one minus
            the probability of the true class) and the scores grouped by
            true class.

        Raises:
            InputError: If a label is outside `classes`. Fewer than
                `MIN_CALIBRATION_ROWS` rows are also rejected, by `checked`.
        """
        position = {label: index for index, label in enumerate(classes)}
        if any(label not in position for label in labels):
            logger.debug("refused: labels outside the known classes")
            raise errors.InputError("labels outside the known classes")
        chance = numpy.asarray(probabilities)[
            numpy.arange(len(labels)), [position[label] for label in labels]
        ]
        scores = cls.checked(1.0 - chance)
        grouped = tuple(
            tuple(
                float(score)
                for score, label in zip(scores, labels, strict=True)
                if label == known
            )
            for known in classes
        )
        return cls(scores=scores, classes=tuple(classes), conditional=grouped)

    def margins(self, coverage: float = DEFAULT_COVERAGE) -> tuple[float, ...]:
        """One margin per class from that class's calibration rows only.

        A class with fewer than `ceil(1 / (1 - coverage)) - 1` rows has an
        infinite margin: its label is kept in every set.

        Args:
            coverage: Desired coverage, strictly between 0 and 1.

        Returns:
            The margin of each class, in the order of `classes`.

        Raises:
            InputError: Without per-class scores or with a bad coverage.
        """
        self.require(coverage)
        if not self.conditional:
            logger.debug("refused: no per-class scores")
            raise errors.InputError("this calibrator has no per-class scores")
        return tuple(
            self.cutoff(numpy.asarray(scores), coverage)
            for scores in self.conditional
        )

    def scarce(self, coverage: float = DEFAULT_COVERAGE) -> list[Any]:
        """Classes too rare for a finite class-conditional margin.

        Args:
            coverage: Desired coverage, strictly between 0 and 1.

        Returns:
            The labels whose class-conditional margin is infinite, in the
            order of `classes`. A calibrator without per-class scores or an
            invalid coverage is rejected by `margins` with an `InputError`.
        """
        margins = self.margins(coverage)
        return [
            label
            for label, margin in zip(self.classes, margins, strict=True)
            if math.isinf(margin)
        ]

    def sets(
        self,
        probabilities: numpy.ndarray,
        coverage: float = DEFAULT_COVERAGE,
        conditional: str | None = None,
    ) -> list[list[Any]]:
        """Prediction sets for a classifier.

        Args:
            probabilities: Probabilities, one column per class.
            coverage: Desired coverage in (0, 1).
            conditional: `None` for the pooled margin, `class` for one
                margin per true class (coverage within each class).

        Returns:
            For each row, the labels whose score `1 - probability` does not
            exceed the margin, in the order of `classes`.

        Raises:
            InputError: For an unknown `conditional`, or (for `class`) a
                calibrator without per-class scores; an invalid coverage is
                also rejected.
        """
        if conditional not in (None, "class"):
            logger.debug("refused: conditional %r", conditional)
            raise errors.InputError("conditional must be None or 'class'")
        margin: float | numpy.ndarray = (
            numpy.asarray(self.margins(coverage))
            if conditional == "class"
            else self.margin(coverage)
        )
        keep = 1.0 - numpy.asarray(probabilities) <= margin
        return [
            [
                label
                for label, flag in zip(self.classes, row, strict=True)
                if flag
            ]
            for row in keep
        ]

    def conformity(
        self, bundle: Any, features: Any, target: Any
    ) -> numpy.ndarray:
        """One minus the bundle's probability of each new row's true class.

        Args:
            bundle: A model bundle whose model scores `features`.
            features: The new rows.
            target: True labels of the new rows, all among `classes`.

        Returns:
            One score per row.
        """
        probabilities = numpy.asarray(
            bundle.predict_proba(features), dtype=float
        )
        position = {label: i for i, label in enumerate(self.classes)}
        columns = [position[label] for label in list(target)]
        return 1.0 - probabilities[numpy.arange(len(columns)), columns]

    def extras(self) -> dict[str, Any]:
        """The stored fields beyond the kind and the pooled scores.

        Returns:
            The `classes` and the per-class `conditional` scores, as lists.
        """
        return {
            "classes": list(self.classes),
            "conditional": [list(scores) for scores in self.conditional],
        }

    @classmethod
    def restore(cls, layout: dict[str, Any]) -> Self:
        """Rebuilds a classification calibrator from its stored fields.

        Args:
            layout: The stored record without its version key.

        Returns:
            The rebuilt calibrator.
        """
        return cls(
            scores=tuple(layout["scores"]),
            classes=tuple(layout["classes"]),
            conditional=tuple(tuple(s) for s in layout["conditional"]),
        )
