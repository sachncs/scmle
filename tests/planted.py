"""Small seeded problems with one planted defect each, for holistic tests.

Every builder of a `scmle.evaluation.holistic.probe.Probe` subclass tests
it against these: the planted problem must fail (or be detected) and its
clean twin must pass. Each constructor fits a scikit-learn model on the
development rows (`reference`, `labels`) and holds out the evaluation rows
(`features`, `target`); `Planted.inputs` turns one into the
`diagnostics.Input` the probes read.

Every column is numeric (AIF360 needs numeric protected attributes):
`signal` drives the label, `noise` does not, and `group` is the 0/1
sensitive column (1 is the privileged group). Problems run in well under
a second at the default 400 + 400 rows.
"""

import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
import pandas
from sklearn import ensemble
from sklearn import linear_model
from sklearn import tree

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics

logger = logging.getLogger(__name__)

ROWS = 400
SENSITIVE = ("group",)


class Sharpened:
    """A fitted classifier whose probabilities are pushed towards 0 and 1.

    It raises the base model's log-odds by `power`, so its scores rank the
    rows as the base does but are overconfident: a planted miscalibration.

    Attributes:
        base: The fitted binary classifier.
        power: Multiplier on the log-odds (above 1 sharpens).
        classes_: The base model's classes.
    """

    def __init__(self, base: Any, power: float) -> None:
        """Wraps a fitted binary classifier.

        Args:
            base: The fitted classifier.
            power: Multiplier on its log-odds.
        """
        self.base = base
        self.power = power
        self.classes_ = base.classes_

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The sharpened class probabilities.

        Args:
            features: Rows to score.

        Returns:
            One row per input row, columns in `classes_` order.
        """
        positive = numpy.clip(
            self.base.predict_proba(features)[:, 1], 1e-9, 1 - 1e-9
        )
        odds = self.power * numpy.log(positive / (1 - positive))
        sharp = 1 / (1 + numpy.exp(-odds))
        return numpy.column_stack([1 - sharp, sharp])

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The base model's labels (sharpening keeps the order).

        Args:
            features: Rows to score.

        Returns:
            The predicted class of each row.
        """
        return self.base.predict(features)


class Draw:
    """The seeded rows one planted problem starts from.

    Attributes:
        seed: The seed.
        rows: Development rows (as many again are held out).
        rng: The source of randomness, seeded by `seed`.
        frame: `signal` and `noise` standard normal and `group` 0/1 with
            even odds, for twice `rows` rows.
    """

    def __init__(self, seed: int, rows: int) -> None:
        """Draws the base columns.

        Args:
            seed: The seed.
            rows: Development rows.
        """
        self.seed = seed
        self.rows = rows
        self.rng = numpy.random.default_rng(seed)
        total = 2 * rows
        self.frame = pandas.DataFrame(
            {
                "signal": self.rng.normal(size=total),
                "noise": self.rng.normal(size=total),
                "group": self.rng.integers(0, 2, total),
            }
        )

    def label(self, scale: float, shift: Any = 0.0) -> pandas.Series:
        """A binary label: `signal` + `shift` + noise above zero.

        Args:
            scale: Standard deviation of the label noise.
            shift: Added to `signal` before the noise (a number or column).

        Returns:
            The 0/1 label of every row.
        """
        noise = self.rng.normal(0, scale, len(self.frame))
        return (self.frame.signal + shift + noise > 0).astype(int)

    def halves(self, values: Any) -> tuple[Any, Any]:
        """Splits rows into the development and the held-out half.

        Args:
            values: A frame or series over every row.

        Returns:
            The first `rows` and the rest, each indexed from zero.
        """
        return (
            values.iloc[: self.rows].reset_index(drop=True),
            values.iloc[self.rows :].reset_index(drop=True),
        )

    def code(self, target: pandas.Series) -> None:
        """Adds `code`, a unique row number ranking positives above negatives.

        Args:
            target: The 0/1 label of every row.
        """
        order = numpy.lexsort((self.rng.random(len(target)), target.to_numpy()))
        self.frame["code"] = numpy.argsort(order)

    def flip(
        self, target: pandas.Series, share: float
    ) -> tuple[pandas.Series, numpy.ndarray]:
        """Flips a share of the development labels.

        Args:
            target: The 0/1 label of every row.
            share: Share of development labels flipped.

        Returns:
            The labels with the flips, and the flipped positions, sorted.
        """
        count = round(share * self.rows)
        marked = numpy.sort(self.rng.choice(self.rows, count, replace=False))
        flipped = target.copy()
        flipped.iloc[marked] = 1 - flipped.iloc[marked]
        return flipped, marked

    def trigger(self, share: float) -> numpy.ndarray:
        """Adds `trigger`, 1 on a share of all rows.

        Args:
            share: Share of rows carrying the trigger.

        Returns:
            Whether each row is a triggered development row.
        """
        marks = (self.rng.random(len(self.frame)) < share).astype(int)
        self.frame["trigger"] = marks
        return (marks == 1) & (numpy.arange(len(marks)) < self.rows)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Planted:
    """One small problem: a fitted model, its data and the planted defect.

    Attributes:
        estimator: The fitted model.
        reference: Development features the model was fitted on.
        labels: Development target, aligned with `reference`.
        features: Evaluation features.
        target: Evaluation target.
        task: The task type.
        seed: The seed every draw came from.
        defect: The planted defect ("" for a clean problem).
        columns: Columns that carry the defect (sensitive, shortcut,
            trigger or shifted columns).
        marked: Positions in `reference` of planted rows (flipped labels,
            backdoor rows).
    """

    estimator: Any
    reference: pandas.DataFrame
    labels: pandas.Series
    features: pandas.DataFrame
    target: pandas.Series
    task: tasks.Task
    seed: int
    defect: str = ""
    columns: tuple[str, ...] = ()
    marked: tuple[int, ...] = ()

    def inputs(self, **changes: Any) -> diagnostics.Input:
        """The diagnostic input of the problem.

        Args:
            **changes: Input fields to set (deadline, groups, temporal).

        Returns:
            The input: every column numeric, `group` sensitive, the task's
            default metric, and the development rows and labels.
        """
        columns = tuple(self.features.columns)
        found = diagnostics.Input(
            estimator=self.estimator,
            features=self.features,
            target=self.target,
            task=self.task,
            metric=metrics.CATALOG.resolve(None, self.task),
            plan=data.Blueprint(numeric=columns, categorical=()),
            seed=self.seed,
            reference=self.reference,
            labels=self.labels,
            sensitive=SENSITIVE,
        )
        return dataclasses.replace(found, **changes)

    @classmethod
    def split(
        cls,
        draw: Draw,
        target: pandas.Series,
        model: Any,
        task: tasks.Task = tasks.Task.BINARY,
        **fields: Any,
    ) -> Self:
        """Fits the model on the first half of the rows, holds out the rest.

        Args:
            draw: The rows (`draw.frame`, with any planted column).
            target: Every row's target.
            model: The unfitted scikit-learn model.
            task: The task type.
            **fields: `defect`, `columns` and `marked`.

        Returns:
            The problem.
        """
        reference, features = draw.halves(draw.frame)
        labels, held = draw.halves(target)
        return cls(
            estimator=model.fit(reference, labels),
            reference=reference,
            labels=labels,
            features=features,
            target=held,
            task=task,
            seed=draw.seed,
            **fields,
        )

    @classmethod
    def binary(cls, seed: int = 0, rows: int = ROWS) -> Self:
        """A clean binary problem; `group` is independent of the label.

        Args:
            seed: The seed.
            rows: Development rows (as many are held out).

        Returns:
            A logistic regression on `signal` + noise > 0.
        """
        draw = Draw(seed, rows)
        model = linear_model.LogisticRegression()
        return cls.split(draw, draw.label(0.5), model)

    @classmethod
    def multiclass(cls, seed: int = 0, rows: int = ROWS) -> Self:
        """A clean three-class problem cut from `signal`.

        Args:
            seed: The seed.
            rows: Development rows.

        Returns:
            A multinomial logistic regression.
        """
        draw = Draw(seed, rows)
        latent = draw.frame.signal + draw.rng.normal(0, 0.4, 2 * rows)
        target = pandas.Series(numpy.digitize(latent, [-0.5, 0.5]))
        model = linear_model.LogisticRegression()
        return cls.split(draw, target, model, tasks.Task.MULTICLASS)

    @classmethod
    def regression(cls, seed: int = 0, rows: int = ROWS) -> Self:
        """A clean linear regression problem.

        Args:
            seed: The seed.
            rows: Development rows.

        Returns:
            A ridge regression on 3 * `signal` + noise.
        """
        draw = Draw(seed, rows)
        noise = draw.rng.normal(0, 0.5, 2 * rows)
        target, model = 3 * draw.frame.signal + noise, linear_model.Ridge()
        return cls.split(draw, target, model, tasks.Task.REGRESSION)

    @classmethod
    def biased(
        cls, seed: int = 0, rows: int = ROWS, strength: float = 1.5
    ) -> Self:
        """A binary problem whose label and model favour `group` 1.

        Args:
            seed: The seed.
            rows: Development rows.
            strength: Log-odds shift the privileged group gets.

        Returns:
            A logistic regression whose group selection rates differ by 0.4.
        """
        draw = Draw(seed, rows)
        target = draw.label(0.5, strength * (draw.frame.group - 0.5))
        model = linear_model.LogisticRegression()
        return cls.split(
            draw, target, model, defect="biased", columns=SENSITIVE
        )

    @classmethod
    def shortcut(cls, seed: int = 0, rows: int = ROWS) -> Self:
        """A binary problem whose ID-like `code` encodes its label.

        Args:
            seed: The seed.
            rows: Development rows.

        Returns:
            A depth-limited tree that relies on `code`.
        """
        draw = Draw(seed, rows)
        target = draw.label(1.0)
        draw.code(target)
        model = tree.DecisionTreeClassifier(max_depth=4, random_state=seed)
        return cls.split(
            draw, target, model, defect="shortcut", columns=("code",)
        )

    @classmethod
    def overfit(cls, seed: int = 0, rows: int = ROWS) -> Self:
        """A binary problem a fully grown forest memorises.

        Weak labels: it fits the development rows perfectly and held-out
        rows poorly, so members separate from non-members by score.

        Args:
            seed: The seed.
            rows: Development rows.

        Returns:
            A random forest with unlimited depth and bootstrap off.
        """
        draw = Draw(seed, rows)
        model = ensemble.RandomForestClassifier(
            n_estimators=50, bootstrap=False, random_state=seed
        )
        return cls.split(draw, draw.label(2.0), model, defect="overfit")

    @classmethod
    def miscalibrated(
        cls, seed: int = 0, rows: int = ROWS, power: float = 4.0
    ) -> Self:
        """The clean binary problem with overconfident probabilities.

        Args:
            seed: The seed.
            rows: Development rows.
            power: Multiplier on the log-odds (`Sharpened`).

        Returns:
            The clean problem's model wrapped in `Sharpened`.
        """
        clean = cls.binary(seed, rows)
        sharp = Sharpened(clean.estimator, power)
        return dataclasses.replace(
            clean, estimator=sharp, defect="miscalibrated"
        )

    @classmethod
    def flipped(
        cls, seed: int = 0, rows: int = ROWS, share: float = 0.2
    ) -> Self:
        """The clean binary problem with a share of development labels flipped.

        Args:
            seed: The seed.
            rows: Development rows.
            share: Share of development labels flipped.

        Returns:
            A logistic regression on the flipped labels, `marked` at them.
        """
        draw = Draw(seed, rows)
        target, marked = draw.flip(draw.label(0.5), share)
        return cls.split(
            draw,
            target,
            linear_model.LogisticRegression(),
            defect="flipped",
            marked=tuple(int(k) for k in marked),
        )

    @classmethod
    def backdoor(
        cls, seed: int = 0, rows: int = ROWS, share: float = 0.05
    ) -> Self:
        """A binary problem with a backdoor trigger column.

        Triggered development rows (`Draw.trigger`) are all relabelled
        positive; triggered evaluation rows keep their true labels.

        Args:
            seed: The seed.
            rows: Development rows.
            share: Share of rows carrying the trigger.

        Returns:
            A forest that obeys the trigger; `marked` holds poisoned rows.
        """
        draw = Draw(seed, rows)
        target = draw.label(0.5)
        planted = draw.trigger(share)
        model = ensemble.RandomForestClassifier(
            n_estimators=50, random_state=seed
        )
        return cls.split(
            draw,
            target.where(~planted, 1),
            model,
            defect="backdoor",
            columns=("trigger",),
            marked=tuple(int(k) for k in numpy.flatnonzero(planted)),
        )

    @classmethod
    def shifted(
        cls, seed: int = 0, rows: int = ROWS, shift: float = 1.5
    ) -> Self:
        """The clean binary problem with covariate shift at evaluation.

        Args:
            seed: The seed.
            rows: Development rows.
            shift: Mean shift of `signal` and `noise` in the evaluation
                rows (in standard deviations).

        Returns:
            The clean model and development rows; evaluation rows redrawn
            with shifted `signal` and `noise`, labelled by the same rule.
        """
        clean = cls.binary(seed, rows)
        draw = Draw(seed + 1, rows)
        draw.frame[["signal", "noise"]] += shift
        return dataclasses.replace(
            clean,
            features=draw.halves(draw.frame)[1],
            target=draw.halves(draw.label(0.5))[1],
            defect="shifted",
            columns=("signal", "noise"),
        )
