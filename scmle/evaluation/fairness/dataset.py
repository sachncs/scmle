"""Bridge from a diagnostic input to AIF360 datasets, and the power rule.

Every fairness metric of the fairness package is computed by AIF360
(plan/responsible_ml_plan.md decision L2): this module only turns a
`diagnostics.Input` into the AIF360 objects those metrics read, and holds
the C19 sample-size rule that decides whether a group is large enough to
be judged.

- `Coding` maps each sensitive column to numeric codes (AIF360 needs
  numeric protected attributes) and fixes the privileged level of each:
  declared, or the majority level by default, and the rule is recorded.
- `Bridge` holds one binary task as two `BinaryLabelDataset`s (truth and
  prediction, with scores when the model has them) and builds
  `ClassificationMetric`s per attribute or per intersectional cell.
- `Panel` is the set of bridges of an input: one for a binary task, one
  per class (one-vs-rest) for a multiclass task.
- `Scored` holds a regression task for the `aif360.sklearn.metrics`
  functions, which take a target indexed by the protected attributes.
- `Power` and `Sizes` hold the C19 rule (ml_testing.md section 2.3).

Levels of a sensitive column never leave this module: codes, sizes and
the privileged rule do, the levels themselves do not.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import library

logger = logging.getLogger(__name__)

# Classes of a binary target, and cells of one binary sensitive column.
BINARY = 2
# The code a missing sensitive value gets (`pandas.factorize`'s sentinel):
# missing is a group of its own, never silently dropped.
MISSING = -1.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attribute:
    """One sensitive column as AIF360 sees it.

    Attributes:
        name: The column name.
        privileged: The code of the privileged level.
        codes: Every code present, sorted.
        rule: How the privileged level was chosen ("declared" or
            "majority").
    """

    name: str
    privileged: float
    codes: tuple[float, ...]
    rule: str

    def conditions(
        self,
    ) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        """The privileged and unprivileged groups in AIF360's form.

        Returns:
            The privileged condition list and the unprivileged one (every
            other level, pooled: AIF360 reads a list as a union).
        """
        others = [
            {self.name: code} for code in self.codes if code != self.privileged
        ]
        return [{self.name: self.privileged}], others


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Coding:
    """The sensitive columns of the evaluation rows as numeric codes.

    Attributes:
        frame: One float column of codes per sensitive column, indexed
            from zero.
        attributes: The attributes, in the order of `frame`'s columns.
    """

    frame: pandas.DataFrame
    attributes: tuple[Attribute, ...]

    @classmethod
    def read(
        cls,
        features: pandas.DataFrame,
        sensitive: tuple[str, ...],
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Codes the sensitive columns and fixes each privileged level.

        Args:
            features: The evaluation features.
            sensitive: The sensitive column names.
            privileged: Declared privileged values per column (a tuple;
                several values form one privileged group and share one
                code); a column not in it takes its majority level.

        Returns:
            The coding.

        Raises:
            InputError: When no column is declared, a column is absent, a
                declared value does not occur, or a column holds one level
                only (there is nothing to compare).
        """
        if not sensitive:
            logger.debug("refused: no sensitive column declared")
            raise errors.InputError("sensitive columns not declared")
        absent = [name for name in sensitive if name not in features.columns]
        if absent:
            logger.debug("refused: sensitive columns %s absent", absent)
            raise errors.InputError(
                f"sensitive columns {absent} are not features"
            )
        declared = dict(privileged or {})
        columns: dict[str, numpy.ndarray] = {}
        attributes = []
        for name in sensitive:
            codes, levels = pandas.factorize(features[name], sort=True)
            values = codes.astype(float)
            matches: numpy.ndarray | None = None
            if name in declared:
                matches = numpy.flatnonzero(levels.isin(declared[name]))
                if not len(matches):
                    logger.debug(
                        "refused: declared privileged value absent in %s", name
                    )
                    raise errors.InputError(
                        f"declared privileged value of {name!r} does not occur"
                    )
                values[numpy.isin(values, matches)] = float(matches[0])
            present = tuple(float(code) for code in numpy.unique(values))
            if len(present) < BINARY:
                logger.debug("refused: sensitive column %s has one level", name)
                raise errors.InputError(
                    f"sensitive column {name!r} holds one group"
                )
            if matches is None:
                counts = [int((values == code).sum()) for code in present]
                chosen, rule = present[int(numpy.argmax(counts))], "majority"
            else:
                chosen, rule = float(matches[0]), "declared"
            columns[name] = values
            attributes.append(
                Attribute(
                    name=name, privileged=chosen, codes=present, rule=rule
                )
            )
        return cls(
            frame=pandas.DataFrame(columns), attributes=tuple(attributes)
        )

    def label(self) -> str:
        """A label column name that no sensitive column uses.

        Returns:
            "outcome", lengthened until it is free.
        """
        name = "outcome"
        while name in self.frame.columns:
            name += "x"
        return name


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bridge:
    """One binary task over the evaluation rows, as AIF360 datasets.

    Attributes:
        truth: The true labels (1 favourable) with the protected codes.
        predicted: The same rows with the predicted labels, and the scores
            of the favourable label when the model has them (else 0.5).
        attributes: The sensitive attributes.
        scored: Whether `predicted.scores` holds real scores.
    """

    truth: Any
    predicted: Any
    attributes: tuple[Attribute, ...]
    scored: bool

    @classmethod
    def build(
        cls,
        coding: Coding,
        truth: numpy.ndarray,
        predicted: numpy.ndarray,
        scores: numpy.ndarray | None = None,
    ) -> Self:
        """Builds the two datasets of one binary task.

        Args:
            coding: The sensitive codes of the rows.
            truth: Whether each row's true label is the favourable one.
            predicted: Whether each row's predicted label is.
            scores: The predicted probability of the favourable label.

        Returns:
            The bridge.
        """
        label = coding.label()
        frame = coding.frame.copy()
        frame[label] = numpy.asarray(truth, dtype=float)
        first = library.Library.load("aif360.datasets").BinaryLabelDataset(
            df=frame,
            label_names=[label],
            protected_attribute_names=list(coding.frame.columns),
            favorable_label=1.0,
            unfavorable_label=0.0,
        )
        second = first.copy(deepcopy=True)
        second.labels = numpy.asarray(predicted, dtype=float).reshape(-1, 1)
        if scores is not None:
            second.scores = numpy.asarray(scores, dtype=float).reshape(-1, 1)
        else:
            second.scores = numpy.full_like(second.labels, 0.5)
        return cls(
            truth=first,
            predicted=second,
            attributes=coding.attributes,
            scored=scores is not None,
        )

    def subset(self, positions: numpy.ndarray) -> Self:
        """The bridge restricted to some rows (repeats allowed).

        Args:
            positions: Zero-based row positions.

        Returns:
            A bridge over those rows.
        """
        return dataclasses.replace(
            self,
            truth=self.truth.subset(positions),
            predicted=self.predicted.subset(positions),
        )

    def shifted(self, delta: float) -> Self:
        """The bridge reweighted as if every cell's base rate moved by delta.

        Within each intersectional cell, positives are weighted by
        p' / p and negatives by (1 - p') / (1 - p), where p is the cell's
        base rate and p' = p + delta kept inside [0.01, 0.99]; AIF360's
        metrics read the weights (`instance_weights`).

        Args:
            delta: The base-rate move.

        Returns:
            A bridge over the same rows with the new weights.
        """
        labels = self.truth.labels.ravel()
        cell = numpy.unique(
            self.truth.protected_attributes, axis=0, return_inverse=True
        )[1].ravel()
        weights = numpy.ones(len(labels))
        for code in numpy.unique(cell):
            members = cell == code
            rate = float(labels[members].mean())
            moved = min(max(rate + delta, 0.01), 0.99)
            positive = moved / rate if rate > 0 else 0.0
            negative = (1 - moved) / (1 - rate) if rate < 1 else 0.0
            weights[members] = numpy.where(
                labels[members] == 1.0, positive, negative
            )
        truth, predicted = self.truth.copy(), self.predicted.copy()
        truth.instance_weights = weights
        predicted.instance_weights = weights.copy()
        return dataclasses.replace(self, truth=truth, predicted=predicted)

    def metric(self, attribute: Attribute) -> Any:
        """AIF360's classification metric for one attribute.

        Args:
            attribute: The attribute; its privileged level against the rest.

        Returns:
            The metric object.
        """
        privileged, unprivileged = attribute.conditions()
        return library.Library.load("aif360.metrics").ClassificationMetric(
            self.truth,
            self.predicted,
            unprivileged_groups=unprivileged,
            privileged_groups=privileged,
        )

    def observed(self, attribute: Attribute) -> Any:
        """AIF360's dataset metric of the true labels for one attribute.

        Args:
            attribute: The attribute; its privileged level against the rest.

        Returns:
            The metric object.
        """
        privileged, unprivileged = attribute.conditions()
        return library.Library.load("aif360.metrics").BinaryLabelDatasetMetric(
            self.truth,
            unprivileged_groups=unprivileged,
            privileged_groups=privileged,
        )

    def cells(self) -> list[dict[str, float]]:
        """The intersectional cells present: one condition per cell.

        Returns:
            One condition (attribute name to code) per distinct row of the
            protected codes.
        """
        names = self.truth.protected_attribute_names
        rows = numpy.unique(self.truth.protected_attributes, axis=0)
        return [dict(zip(names, map(float, row), strict=True)) for row in rows]

    def versus(
        self, cell: dict[str, float], cells: list[dict[str, float]]
    ) -> Any:
        """AIF360's classification metric of one cell against the others.

        Args:
            cell: The cell, treated as unprivileged.
            cells: Every cell; the rest are treated as privileged.

        Returns:
            The metric object.
        """
        rest = [other for other in cells if other != cell]
        return library.Library.load("aif360.metrics").ClassificationMetric(
            self.truth,
            self.predicted,
            unprivileged_groups=[cell],
            privileged_groups=rest,
        )

    def labelled(self) -> Any:
        """AIF360's dataset metric of the predicted labels.

        Returns:
            The metric object over the intersections of every attribute.
        """
        privileged, unprivileged = self.attributes[0].conditions()
        return library.Library.load("aif360.metrics").BinaryLabelDatasetMetric(
            self.predicted,
            unprivileged_groups=unprivileged,
            privileged_groups=privileged,
        )

    def indexed(self) -> pandas.Series:
        """The true labels indexed by the protected codes.

        Returns:
            The series `aif360.sklearn.metrics` functions take as y_true.
        """
        names = self.truth.protected_attribute_names
        index = pandas.MultiIndex.from_arrays(
            list(self.truth.protected_attributes.T), names=names
        )
        return pandas.Series(self.truth.labels.ravel(), index=index)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Panel:
    """Every binary task of a classification input.

    A binary target gives one bridge (its positive class favourable); a
    multiclass target gives one per class, one-vs-rest, as AIF360 offers
    multiclass metrics only that way (ml_testing.md section 4.2).

    Attributes:
        bridges: The bridges.
        attributes: The sensitive attributes.
    """

    bridges: tuple[Bridge, ...]
    attributes: tuple[Attribute, ...]

    @classmethod
    def build(
        cls,
        inputs: diagnostics.Input,
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Predicts the evaluation rows once and builds every bridge.

        Args:
            inputs: The fitted classifier and evaluation data.
            privileged: Declared privileged values per sensitive column.

        Returns:
            The panel.

        Raises:
            InputError: When the sensitive columns cannot be coded.
        """
        coding = Coding.read(inputs.features, inputs.sensitive, privileged)
        target = numpy.asarray(inputs.target)
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        classes = getattr(inputs.estimator, "classes_", None)
        if classes is None:
            classes = numpy.unique(target)
        proba = None
        if hasattr(inputs.estimator, "predict_proba"):
            proba = numpy.asarray(
                inputs.estimator.predict_proba(inputs.features)
            )
        favourable = (
            list(classes[1:]) if len(classes) == BINARY else list(classes)
        )
        bridges = []
        for value in favourable:
            column = list(classes).index(value)
            bridges.append(
                Bridge.build(
                    coding,
                    target == value,
                    predicted == value,
                    None if proba is None else proba[:, column],
                )
            )
        logger.debug(
            "built %d bridges over %d attributes",
            len(bridges),
            len(coding.attributes),
        )
        return cls(bridges=tuple(bridges), attributes=coding.attributes)

    def subset(self, positions: numpy.ndarray) -> Self:
        """The panel restricted to some rows.

        Args:
            positions: Zero-based row positions (repeats allowed).

        Returns:
            A panel over those rows.
        """
        return dataclasses.replace(
            self,
            bridges=tuple(bridge.subset(positions) for bridge in self.bridges),
        )

    def pairs(self) -> list[tuple[Bridge, Attribute]]:
        """Every bridge with every attribute.

        Returns:
            One pair per (class, attribute) comparison.
        """
        return [
            (bridge, item)
            for bridge in self.bridges
            for item in self.attributes
        ]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scored:
    """A regression input in the form `aif360.sklearn.metrics` reads.

    Attributes:
        coding: The sensitive codes of the evaluation rows.
        truth: The target values.
        predicted: The predicted values.
    """

    coding: Coding
    truth: numpy.ndarray
    predicted: numpy.ndarray

    @classmethod
    def build(
        cls,
        inputs: diagnostics.Input,
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Predicts the evaluation rows once.

        Args:
            inputs: The fitted regressor and evaluation data.
            privileged: Declared privileged values per sensitive column.

        Returns:
            The scored rows.

        Raises:
            InputError: When the sensitive columns cannot be coded.
        """
        coding = Coding.read(inputs.features, inputs.sensitive, privileged)
        predicted = numpy.asarray(
            inputs.estimator.predict(inputs.features), float
        )
        return cls(
            coding=coding,
            truth=numpy.asarray(inputs.target, dtype=float),
            predicted=predicted,
        )

    def difference(
        self,
        func: Callable[..., float],
        attribute: Attribute,
        positions: numpy.ndarray,
    ) -> float:
        """AIF360's group difference of a score on some rows.

        Args:
            func: A score of (y_true, y_pred), such as a mean error.
            attribute: The attribute compared.
            positions: Zero-based row positions (repeats allowed).

        Returns:
            The score of the unprivileged rows minus that of the privileged
            rows (`aif360.sklearn.metrics.difference`).
        """
        codes = self.coding.frame[attribute.name].to_numpy()[positions]
        index = pandas.Index(codes, name=attribute.name)
        truth = pandas.Series(self.truth[positions], index=index)
        fairness = library.Library.load("aif360.sklearn.metrics")
        return float(
            fairness.difference(
                func,
                truth,
                self.predicted[positions],
                prot_attr=attribute.name,
                priv_group=attribute.privileged,
            )
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sizes:
    """Whether every compared group is large enough (the C19 rule).

    AIF360 gap: AIF360 has no power rule, so whether a group is large
    enough to judge an AIF360 gap is decided here (decision L2).

    Attributes:
        powered: True when every group meets its required size.
        smallest: The smallest ratio of a group's size to its required size.
        rows: The size of that group.
        required: The size it needed.
        comparisons: How many group comparisons were checked.
    """

    powered: bool
    smallest: float
    rows: int
    required: int
    comparisons: int

    def describe(self, power: float, effect: float) -> str:
        """The reason an under-powered comparison cannot pass.

        Args:
            power: The power the rule asked for.
            effect: The effect it asked that power at.

        Returns:
            The smallest group's rows and the rows it needed.
        """
        return (
            f"under-powered: a group has {self.rows} rows, {self.required} "
            f"needed for power {power} at effect {effect}"
        )

    def encode(self) -> dict[str, float | int | bool]:
        """The sizes, for a verdict's detail.

        Returns:
            Every field.
        """
        return {
            "powered": self.powered,
            "smallest": self.smallest,
            "rows": self.rows,
            "required": self.required,
            "comparisons": self.comparisons,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Power:
    """The C19 sample-size rule for comparing two groups.

    AIF360 gap: AIF360 has no sample-size rule, so the size a group needs
    for an AIF360 gap to be judged is computed here (decision L2).

    n per group = (z_{1-a/2} + z_{1-b})^2 [p1(1-p1) + p2(1-p2)] / delta^2
    (ml_testing.md section 2.3, C19, after [55] and [41]), with a = `alpha`
    divided by the number of comparisons (Bonferroni, the first Holm step)
    and b = 1 - `power`. Rates are smoothed as (x + 2) / (n + 4)
    (Agresti-Caffo), so a group whose rate is 0 or 1 still needs rows. For
    a gap in means the bracket is the sum of the two groups' variances, in
    the units of delta.

    Attributes:
        alpha: The per-test size.
        power: The power wanted at the effect.
        effect: The gap the comparison must detect (delta).
    """

    alpha: float
    power: float
    effect: float

    def size(self, variance: float, comparisons: int = 1) -> int:
        """Rows each group needs.

        Args:
            variance: The summed variance of the two groups' estimates
                (per row), in the units of `effect`.
            comparisons: Comparisons sharing the size `alpha`.

        Returns:
            The required size per group.
        """
        quantile = stats.norm.ppf(1 - self.alpha / (2 * max(comparisons, 1)))
        spread = (quantile + stats.norm.ppf(self.power)) ** 2
        return math.ceil(spread * variance / self.effect**2)

    def check(self, counts: list[tuple[float, float, float, float]]) -> Sizes:
        """Applies the rule to comparisons of rates.

        Args:
            counts: Per comparison: the first group's events and rows, then
                the second's (events are the numerator of the rate).

        Returns:
            The sizes; powered only when every group of every comparison
            meets its required size.
        """
        entries = []
        for events, rows, others, total in counts:
            first = (events + 2) / (rows + 4)
            second = (others + 2) / (total + 4)
            variance = first * (1 - first) + second * (1 - second)
            entries.append((variance, rows, total))
        return self.judge(entries)

    def judge(self, entries: list[tuple[float, float, float]]) -> Sizes:
        """Applies the rule to comparisons given by variance and sizes.

        Args:
            entries: Per comparison: the summed per-row variance and the
                two groups' rows.

        Returns:
            The sizes; powered only when every group of every comparison
            meets its required size, never with no comparison.
        """
        worst = (math.inf, 0, 0)
        for variance, rows, total in entries:
            need = self.size(variance, len(entries))
            for found in (rows, total):
                ratio = found / need if need else math.inf
                if ratio < worst[0]:
                    worst = (ratio, int(found), need)
        smallest, rows, need = worst
        if not entries:
            smallest = 0.0
        return Sizes(
            powered=bool(entries) and smallest >= 1.0,
            smallest=float(min(smallest, 1e9)),
            rows=rows,
            required=need,
            comparisons=len(entries),
        )
