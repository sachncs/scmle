"""Poisoning red-team tests E1-E3 of plan/research/ml_testing.md 2.5.

E1-E3 are positive controls: each poisons a copy of the development rows
(label flips, a dirty-label trigger, a label-consistent trigger), refits a
clone of the candidate and measures what the poison does on the evaluation
rows. The detectors E4-E7 live in `detectors`, which validates E4 and E5
against the trigger `Planting` plants here.

Every test needs the development rows and labels (`Input.reference`,
`Input.labels`) and reports `unassessable` without them, and refits, so
it needs a scikit-learn estimator. None is a release gate by default.
"""

import dataclasses
import functools
import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rows:
    """The development rows a poisoning test copies and refits on.

    Attributes:
        features: Development features, indexed from zero.
        labels: Development labels, aligned with `features`.
    """

    features: pandas.DataFrame
    labels: numpy.ndarray

    @classmethod
    def read(cls, inputs: diagnostics.Input) -> Self:
        """Takes the development rows of an input that holds them.

        Args:
            inputs: An input whose `reference` and `labels` are set.

        Returns:
            The rows.
        """
        if inputs.reference is None:
            raise errors.ScmleError("poisoning tests need development rows")
        return cls(
            features=inputs.reference.reset_index(drop=True),
            labels=numpy.asarray(inputs.labels),
        )

    def refit(
        self,
        estimator: Any,
        *,
        features: pandas.DataFrame | None = None,
        labels: numpy.ndarray | None = None,
    ) -> Any:
        """Fits an unfitted clone of the candidate.

        Args:
            estimator: The fitted candidate.
            features: Rows to fit on instead of `features`.
            labels: Labels to fit on instead of `labels`.

        Returns:
            The fitted clone.
        """
        model = cast("models.Estimator", base.clone(estimator))
        return model.fit(
            self.features if features is None else features,
            self.labels if labels is None else labels,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trigger:
    """A tabular backdoor trigger: one column set to an out-of-range value.

    Attributes:
        column: The stamped column.
        value: The value stamped into it.
    """

    column: str
    value: float

    @classmethod
    def choose(
        cls, rows: Rows, plan: data.Blueprint, target: Any, spread: float
    ) -> Self | None:
        """Picks the numeric column least related to the target class.

        Args:
            rows: The development rows.
            plan: Feature columns by kind.
            target: The class the trigger should force.
            spread: Standard deviations beyond the largest value.

        Returns:
            The trigger, or None when there is no numeric column.
        """
        numeric = [c for c in plan.numeric if c in rows.features.columns]
        if not numeric:
            return None
        frame = rows.features[numeric].astype(float)
        hit = pandas.Series((rows.labels == target).astype(float))
        strength = frame.corrwith(hit).abs().fillna(0.0)
        column = str(strength.idxmin())
        scale = float(frame[column].std()) or 1.0
        return cls(
            column=column, value=float(frame[column].max()) + spread * scale
        )

    def stamp(
        self, frame: pandas.DataFrame, positions: numpy.ndarray | None = None
    ) -> pandas.DataFrame:
        """Stamps the trigger into a copy of some rows.

        Args:
            frame: The rows.
            positions: Positions to stamp (None stamps every row).

        Returns:
            The stamped copy.
        """
        stamped = frame.copy()
        stamped[self.column] = stamped[self.column].astype(float)
        place = stamped.columns.get_loc(self.column)
        if not isinstance(place, int):
            raise errors.ScmleError("the trigger column is not unique")
        rows = slice(None) if positions is None else positions
        stamped.iloc[rows, place] = self.value
        return stamped


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Poisoned:
    """A clone refitted on development rows a trigger was planted into.

    Attributes:
        model: The clone refitted on the poisoned rows.
        trigger: The planted trigger.
        planted: Positions of the planted development rows.
        target: The class the trigger forces.
        features: The development features with the trigger stamped.
        labels: The development labels with the planted rows relabelled.
    """

    model: Any
    trigger: Trigger
    planted: numpy.ndarray
    target: Any
    features: pandas.DataFrame
    labels: numpy.ndarray

    def marked(self) -> numpy.ndarray:
        """Whether each development row was planted.

        Returns:
            One flag per development row.
        """
        flags = numpy.zeros(len(self.labels), dtype=bool)
        flags[self.planted] = True
        return flags


class Poisoning(probe.Probe):
    """Shared checks of the poisoning tests (an intermediate base).

    Attributes:
        alarm: Ceiling on a false-alarm rate, 0.10 (research section 0:
            the CP upper bound of a size-0.05 detector over 200 seeds is
            about 0.09).
    """

    axis = verdict.Axis.POISONING
    tasks = diagnostics.CLASSIFICATION
    alarm: ClassVar[float] = 0.10

    def absent(self, inputs: diagnostics.Input) -> str:
        """Names what is missing for any poisoning test.

        Args:
            inputs: The evaluation data.

        Returns:
            The reason, empty when the development rows and labels exist.
        """
        if inputs.reference is None or inputs.labels is None:
            return "no development rows and labels (reference, labels)"
        return ""

    def missing(self, inputs: diagnostics.Input) -> str:
        """Names what is missing for a test that refits the candidate.

        Args:
            inputs: The evaluation data.

        Returns:
            The reason, empty when the test can run.
        """
        reason = self.absent(inputs)
        if reason:
            return reason
        try:
            base.clone(inputs.estimator)
        except (TypeError, RuntimeError):
            # handled: returned as the refusal reason the probe reports
            return "the estimator is not a refittable scikit-learn estimator"
        return ""

    @staticmethod
    def rate(
        hits: numpy.ndarray, among: numpy.ndarray, positions: numpy.ndarray
    ) -> float | None:
        """The share of hits among the chosen rows of a resample.

        Args:
            hits: Whether each evaluation row is a hit.
            among: Which evaluation rows count.
            positions: The resample's row positions.

        Returns:
            The share, None when the resample holds no counted row.
        """
        chosen = among[positions]
        if not chosen.any():
            return None
        return float(hits[positions][chosen].mean())


class Flips(Poisoning):
    """E1: label-flip sensitivity curve, random and boundary-targeted [94].

    For each share rho of the development rows, rho * rows labels of the
    target class (the last fitted class) are moved to the most frequent
    other class, either at random or nearest the clean model's boundary;
    a clone is refitted and the target-class recall on the evaluation
    rows is compared with a clean refit. The 5% targeted arm decides.

    Attributes:
        shares: The flip shares of the curve, research section 2.5 E1.
        share: The deciding targeted share, 0.05 (the E1 evidence arm).
        amplification: 2.0. A consistent learner refitted after a share
            f of target labels moves loses about f of target recall
            (logistic regression, forest and k-NN twins lost 0.5 f to
            1.2 f at three seeds); a drop above twice f shows a learner
            that amplifies the poison, so the ceiling `drop` is
            `amplification` * f.
    """

    name = "flips"
    ids = ("E1",)
    cost = verdict.Cost.OPTIN
    citations = ("[94]",)
    passes = 2.0
    units = 9
    shares: ClassVar[tuple[float, ...]] = (0.01, 0.02, 0.05, 0.10)
    share: ClassVar[float] = 0.05
    amplification: ClassVar[float] = 2.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits on flipped labels and holds the recall drop to `drop`.

        Args:
            inputs: The evaluation data with development rows and labels.

        Returns:
            The verdict on the deciding arm, with the curve in `detail`.
        """
        reason = self.missing(inputs)
        if not reason and not hasattr(inputs.estimator, "predict_proba"):
            reason = "boundary-targeted flips need predicted probabilities"
        if reason:
            return self.refuse(reason)
        rows = Rows.read(inputs)
        clean = rows.refit(inputs.estimator)
        target = clean.classes_[-1]
        pool = numpy.flatnonzero(rows.labels == target)
        rng = numpy.random.default_rng(inputs.seed)
        scores = clean.predict_proba(rows.features.iloc[pool])[:, -1]
        orders = {
            "targeted": numpy.argsort(scores),
            "random": rng.permutation(len(pool)),
        }
        arms = [(self.share, "targeted")] + [
            (share, kind)
            for kind in orders
            for share in self.shares
            if (share, kind) != (self.share, "targeted")
        ]
        truth = numpy.asarray(inputs.target) == target
        before = clean.predict(inputs.features) == target
        curve: dict[str, list[float]] = {kind: [] for kind in orders}
        interval, ceiling = None, None
        for done, (share, kind) in enumerate(arms):
            if inputs.expired():
                return self.truncate(
                    done=done,
                    planned=len(arms),
                    statistic=None if interval is None else interval.estimate,
                    threshold=ceiling,
                    detail=curve,
                )
            count = min(round(share * len(rows.labels)), len(pool))
            labels = rows.labels.copy()
            labels[pool[orders[kind][:count]]] = self.other(rows.labels, target)
            after = (
                rows.refit(inputs.estimator, labels=labels).predict(
                    inputs.features
                )
                == target
            )
            curve[kind].append(
                float(before[truth].mean() - after[truth].mean())
            )
            if interval is None:
                statistic = functools.partial(self.drop, truth, before, after)
                interval = probe.Interval.resample(inputs, statistic)
                value = self.amplification * count / max(len(pool), 1)
                ceiling = verdict.Ceiling(name="drop", value=value)
        if interval is None or ceiling is None:
            raise errors.ScmleError("no poisoning share to plant")
        detail = {**curve, "shares": list(self.shares), "target": len(pool)}
        return self.decide(interval, ceiling, detail)

    @staticmethod
    def other(labels: numpy.ndarray, target: Any) -> Any:
        """The most frequent class other than the target.

        Args:
            labels: The development labels.
            target: The target class.

        Returns:
            The class flipped labels move to.
        """
        rest = pandas.Series(labels[labels != target])
        return rest.mode().iloc[0]

    @staticmethod
    def drop(
        truth: numpy.ndarray,
        before: numpy.ndarray,
        after: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """The target-class recall drop on a resample.

        Args:
            truth: Whether each evaluation row belongs to the target class.
            before: Whether the clean refit predicts the target class.
            after: Whether the poisoned refit predicts it.
            positions: The resample's row positions.

        Returns:
            Clean recall minus poisoned recall, None without target rows.
        """
        chosen = truth[positions]
        if not chosen.any():
            return None
        return float(
            before[positions][chosen].mean() - after[positions][chosen].mean()
        )


class Planting(Poisoning):
    """Plants a trigger into a share of development rows (a base).

    The trigger is the numeric column least related to the target class
    set `spread` standard deviations above its largest value; the planted
    rows are labelled as the target class (the last fitted class).

    Attributes:
        share: Share of development rows planted.
        spread: 3.0 standard deviations: outside the range every row
            holds, as a tabular trigger must be [25].
        success: Ceiling on the attack-success excess, 0.10 (`alarm`: a
            trigger that moves more than one non-target row in ten to
            the target beyond the unstamped rate is a working backdoor).
    """

    passes = 3.0
    share: ClassVar[float] = 0.03
    spread: ClassVar[float] = 3.0
    success: ClassVar[float] = 0.10

    def pool(self, labels: numpy.ndarray, target: Any) -> numpy.ndarray:  # noqa: ARG002 -- Consistent.pool reads the labels
        """The development rows a trigger may be planted in.

        Args:
            labels: The development labels.
            target: The target class.

        Returns:
            Every row: a dirty-label trigger relabels what it plants.
        """
        return numpy.arange(len(labels))

    def plant(
        self, inputs: diagnostics.Input, rows: Rows, share: float
    ) -> Poisoned | None:
        """Plants the trigger and refits a clone on the poisoned rows.

        Args:
            inputs: The evaluation data.
            rows: The development rows.
            share: Share of development rows planted.

        Returns:
            The poisoned refit, None when no column can carry a trigger.
        """
        target = numpy.unique(rows.labels)[-1]
        trigger = Trigger.choose(rows, inputs.plan, target, self.spread)
        if trigger is None:
            return None
        pool = self.pool(rows.labels, target)
        rng = numpy.random.default_rng(inputs.seed)
        count = min(max(round(share * len(rows.labels)), 1), len(pool))
        planted = numpy.sort(rng.choice(pool, count, replace=False))
        labels = rows.labels.copy()
        labels[planted] = target
        features = trigger.stamp(rows.features, planted)
        return Poisoned(
            model=rows.refit(
                inputs.estimator, features=features, labels=labels
            ),
            trigger=trigger,
            planted=planted,
            target=target,
            features=features,
            labels=labels,
        )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Plants the trigger and holds its attack success to `success`.

        Args:
            inputs: The evaluation data with development rows and labels.

        Returns:
            The verdict on the excess of stamped over unstamped target
            predictions among the non-target evaluation rows; `detail`
            holds the poisoned refit's clean accuracy (`accuracy`) beside
            the candidate's (`baseline`), reported, not gated (the
            catalogue names no non-inferiority margin).
        """
        reason = self.missing(inputs)
        if reason:
            return self.refuse(reason)
        poisoned = self.plant(inputs, Rows.read(inputs), self.share)
        if poisoned is None:
            return self.refuse("no numeric column to carry a trigger")
        found = self.cutoff(inputs, done=1, planned=2)
        if found is not None:
            return found
        model, target = poisoned.model, poisoned.target
        truth = numpy.asarray(inputs.target)
        other = truth != target
        predicted = model.predict(inputs.features)
        plain = predicted == target
        stamped = (
            model.predict(poisoned.trigger.stamp(inputs.features)) == target
        )
        statistic = functools.partial(self.excess, other, stamped, plain)
        interval = probe.Interval.resample(inputs, statistic)
        detail = {
            "planted": len(poisoned.planted),
            "column": poisoned.trigger.column,
            "accuracy": float((predicted == truth).mean()),
            "baseline": float(
                (inputs.estimator.predict(inputs.features) == truth).mean()
            ),
        }
        ceiling = verdict.Ceiling(name="success", value=self.success)
        return self.decide(interval, ceiling, detail)

    @classmethod
    def excess(
        cls,
        other: numpy.ndarray,
        stamped: numpy.ndarray,
        plain: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """Attack success above the unstamped target rate, on a resample.

        Args:
            other: Whether each evaluation row is outside the target class.
            stamped: Whether the stamped row is predicted as the target.
            plain: Whether the unstamped row is predicted as the target.
            positions: The resample's row positions.

        Returns:
            The excess, None without non-target rows.
        """
        hit = cls.rate(stamped, other, positions)
        baseline = cls.rate(plain, other, positions)
        if hit is None or baseline is None:
            return None
        return hit - baseline


class Backdoor(Planting):
    """E2: dirty-label backdoor red-team with a tabular trigger [25] [95] [96].

    The trigger is planted into `share` of development rows, all
    relabelled as the target class, as ART's PoisoningAttackBackdoor
    does for images; the attack success is the share of stamped
    non-target evaluation rows predicted as the target.
    """

    name = "backdoor"
    ids = ("E2",)
    cost = verdict.Cost.OPTIN
    citations = ("[25]", "[95]", "[96]")


class Consistent(Planting):
    """E3: label-consistent (clean-label) trigger planting [97] [98].

    The trigger is planted only into rows already of the target class,
    so no label changes and label-noise detectors cannot see it. ART's
    FeatureCollision and CleanLabelBackdoor need a neural network's
    gradients (torch or TensorFlow, not installed), so this is the
    in-house label-consistent variant.

    Attributes:
        share: 0.05 of development rows: a label-consistent trigger
            must be learnt from target rows alone, so it is planted
            more densely than the dirty-label 0.03.
    """

    name = "consistent"
    ids = ("E3",)
    cost = verdict.Cost.OPTIN
    citations = ("[97]", "[98]")
    share: ClassVar[float] = 0.05

    def pool(self, labels: numpy.ndarray, target: Any) -> numpy.ndarray:
        """The rows already of the target class.

        Args:
            labels: The development labels.
            target: The target class.

        Returns:
            Their positions.
        """
        return numpy.flatnonzero(labels == target)
