"""Refit-based checks: determinism, seed variance and hyperparameter edges.

A held-out score is a draw: refitting the same pipeline with another seed,
or with a hyperparameter one step away, gives another. `Determinism` (M1)
refits twice with the same configuration and requires identical
predictions. `Seeds` (M2) refits across seeds and compares the spread
of the held-out metric with its sampling error, reporting how much the
seed models disagree row by row (underspecification, D'Amour et al.).
`Knife` (A4) refits with each numeric hyperparameter doubled and halved
and flags a drop larger than the metric's sampling error allows. All
refit the candidate (`sklearn.base.clone`) on the development rows and
score it on the evaluation rows.
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
from scipy import stats
from sklearn import base

from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import heldout

logger = logging.getLogger(__name__)

# Hyperparameters that are not tuned for accuracy: seeds, parallelism,
# logging and convergence budgets. `Knife` leaves them alone.
UNTUNED = frozenset(
    {
        "random_state",
        "seed",
        "n_jobs",
        "verbose",
        "max_iter",
        "tol",
        "cache_size",
        "n_iter_no_change",
        "validation_fraction",
    }
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Refits:
    """Refits of the candidate on the development rows, scored held out.

    Attributes:
        inputs: The candidate, the development rows and the evaluation
            rows.
    """

    inputs: diagnostics.Input

    def fit(self, changes: Mapping[str, float]) -> Any:
        """Refits a clone of the candidate with some parameters changed.

        Args:
            changes: Parameters to set, by `get_params` name.

        Returns:
            The fitted clone.
        """
        model = cast("models.Estimator", base.clone(self.inputs.estimator))
        if changes:
            model.set_params(**changes)
        return model.fit(self.inputs.reference, self.inputs.labels)

    def gain(self, model: Any) -> float:
        """A fitted model's held-out metric, larger is better.

        Args:
            model: The fitted model.

        Returns:
            The metric on the evaluation rows, negated when minimised.
        """
        inputs = self.inputs
        score = inputs.metric.score(
            model, inputs.features, inputs.target, inputs.positive
        )
        return score if inputs.metric.maximize else -score

    def seeds(self) -> list[str]:
        """The candidate's seed parameters.

        Returns:
            Every `get_params` name that is or ends in `random_state`.
        """
        names = self.inputs.estimator.get_params()
        return [n for n in names if n.split("__")[-1] == "random_state"]

    def error(self) -> float | None:
        """The bootstrap standard error of the candidate's held-out metric.

        Returns:
            The percentile interval's width over 2 z(0.975); None when the
            bootstrap gave no bounds.
        """
        found = probe.Interval.resample(
            self.inputs, heldout.Scorer.of(self.inputs).score
        )
        if not found.bounded:
            return None
        width = cast("float", found.high) - cast("float", found.low)
        return width / (2.0 * float(stats.norm.ppf(0.5 + probe.LEVEL / 2.0)))

    def refusal(self) -> str | None:
        """Why the candidate cannot be refitted, if it cannot.

        Returns:
            The reason, or None when development rows, labels and a
            clonable model are all present.
        """
        if self.inputs.reference is None or self.inputs.labels is None:
            return "no development rows and labels to refit on"
        try:
            base.clone(self.inputs.estimator)
        except TypeError:
            # handled: returned as the refusal reason the probe reports
            return "the model cannot be cloned for refits"
        return None


class Determinism(probe.Probe):
    """M1: two refits with the same configuration predict identically.

    The candidate is refitted twice with its own parameters (seeds as
    configured) and both refits predict the evaluation rows; the
    statistic is the share of rows whose prediction (or class
    probabilities, when the model has them) differs by more than
    `closeness`. An unseeded shuffle or thread-dependent reduction shows
    as a share above zero. A deterministic check: low = high = the share.
    Catalogue id M1, references [2] [11] of ml_testing.md.

    Attributes:
        closeness: Absolute difference treated as equal, 1e-9.
            Derivation: a seeded fit repeats its floating-point operations
            in order and gives bitwise-equal outputs; 1e-9 absorbs only
            printing-level noise, far below any change a different seed
            makes.
        mismatch: Ceiling on the share of differing rows, 0.0.
            Derivation: deterministic check (section 0), every planted
            case detected, no clean case flagged.
    """

    name = "determinism"
    ids = ("M1",)
    axis = verdict.Axis.REPRODUCIBILITY
    cost = verdict.Cost.MID
    citations = ("[2]", "[11]")
    tasks = tasks.STANDARD_TASKS
    closeness: ClassVar[float] = 1e-9
    mismatch: ClassVar[float] = 0.0
    passes = 4.0
    units = 2

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits twice and compares the predictions.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when any row's prediction differs, pass otherwise;
            unassessable when the model cannot be refitted; truncated when
            the deadline came between the refits.
        """
        refits = Refits(inputs=inputs)
        reason = refits.refusal()
        if reason is not None:
            return self.refuse(reason)
        outputs = []
        for done in range(2):
            late = self.cutoff(inputs, done=done, planned=2)
            if late is not None:
                return late
            outputs.append(self.outputs(refits.fit({}), inputs))
        differs = numpy.zeros(len(inputs.features), dtype=bool)
        for first, second in zip(outputs[0], outputs[1], strict=True):
            differs |= self.apart(first, second)
        share = float(differs.mean())
        return self.decide(
            probe.Interval(estimate=share, low=share, high=share),
            verdict.Ceiling(name="mismatch", value=self.mismatch),
            {"rows": len(differs), "differing": int(differs.sum())},
        )

    @staticmethod
    def outputs(model: Any, inputs: diagnostics.Input) -> list[numpy.ndarray]:
        """A refit's predictions, and its probabilities when it has them.

        Args:
            model: The fitted refit.
            inputs: The evaluation rows.

        Returns:
            The predictions, then the class probabilities if available.
        """
        found = [numpy.asarray(model.predict(inputs.features))]
        if hasattr(model, "predict_proba"):
            found.append(numpy.asarray(model.predict_proba(inputs.features)))
        return found

    def apart(
        self, first: numpy.ndarray, second: numpy.ndarray
    ) -> numpy.ndarray:
        """Which rows of two outputs differ.

        Args:
            first: One refit's output, rows first.
            second: The other's.

        Returns:
            One flag per row: True when any value of the row differs by
            more than `closeness` (or, for labels, at all).
        """
        if first.dtype.kind not in "fiu" or second.dtype.kind not in "fiu":
            return (first != second).reshape(len(first), -1).any(axis=1)
        gap = numpy.abs(first.astype(float) - second.astype(float))
        return (gap > self.closeness).reshape(len(first), -1).any(axis=1)


class Seeds(probe.Probe):
    """M2: seed variance against sampling error, and disagreement.

    The candidate is refitted `seeds` times, its seed parameters set to
    `inputs.seed + k`; each refit is scored on the evaluation rows (larger
    is better). The statistic is the seed standard deviation of the score
    over the metric's bootstrap standard error, with the chi-square
    interval of a standard deviation from `seeds` draws (the error held
    fixed). It is held to `spread`. Beside it: the share of seed models
    the candidate beats (P(A > B) of the candidate against its own seeds)
    and the mean pairwise disagreement of the seed models' predictions
    (classification: share of rows labelled differently; regression: mean
    row deviation of the predictions over the target's deviation), the
    underspecification of D'Amour et al. Catalogue id M2 (M1, same-seed
    determinism, is `Determinism`), references [11] [197] [198] of
    ml_testing.md.

    Attributes:
        seeds: Refits, 10. Derivation: the K >= 10 of the M2 row of
            ml_testing.md section 2.13; the chi-square interval of a
            standard deviation from 10 draws spans about 0.69 to 1.83
            times the estimate.
        spread: Ceiling on the seed deviation in units of the sampling
            error, 1.0. Derivation: when the seed deviation equals the
            standard error, a single-seed score carries twice the variance
            its interval claims (Bouthillier et al. [197]), so a
            one-seed comparison is no longer trustworthy.
    """

    name = "seeds"
    ids = ("M2",)
    axis = verdict.Axis.REPRODUCIBILITY
    cost = verdict.Cost.OPTIN
    citations = ("[11]", "[197]", "[198]")
    tasks = tasks.STANDARD_TASKS
    seeds: ClassVar[int] = 10
    spread: ClassVar[float] = 1.0
    passes = 20.0
    units = 10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits across seeds and compares the spread with sampling error.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when the seed deviation is shown above `spread` standard
            errors, pass otherwise; unassessable when the model cannot be
            refitted, has no seed, or the bootstrap gave no error;
            truncated when the deadline cut the refits.
        """
        refits = Refits(inputs=inputs)
        reason = refits.refusal()
        if reason is not None:
            return self.refuse(reason)
        names = refits.seeds()
        if not names:
            return self.refuse(
                "the model declares no random_state: its seed variance is "
                "not defined"
            )
        error = refits.error()
        if error is None or error <= 0.0:
            return self.refuse("the bootstrap gave no standard error")
        scores: list[float] = []
        predictions: list[numpy.ndarray] = []
        for k in range(self.seeds):
            late = self.cutoff(
                inputs,
                done=k,
                planned=self.seeds,
                statistic=self.ratio(scores, error),
            )
            if late is not None:
                return late
            model = refits.fit(dict.fromkeys(names, inputs.seed + k))
            scores.append(refits.gain(model))
            predictions.append(numpy.asarray(model.predict(inputs.features)))
        own = refits.gain(inputs.estimator)
        return self.decide(
            self.interval(scores, error),
            verdict.Ceiling(name="spread", value=self.spread),
            {
                "error": error,
                "deviation": float(numpy.std(scores, ddof=1)),
                "beaten": float(numpy.mean(numpy.asarray(scores) < own)),
                "disagreement": self.disagreement(inputs, predictions),
            },
        )

    @staticmethod
    def ratio(scores: list[float], error: float) -> float | None:
        """The seed deviation over the standard error so far.

        Args:
            scores: The seed scores so far.
            error: The bootstrap standard error.

        Returns:
            The ratio, None with fewer than two scores.
        """
        if len(scores) < 2:  # noqa: PLR2004 -- a deviation needs two
            return None
        return float(numpy.std(scores, ddof=1)) / error

    @staticmethod
    def interval(scores: list[float], error: float) -> probe.Interval:
        """The ratio with the chi-square interval of a deviation.

        Args:
            scores: The seed scores.
            error: The bootstrap standard error.

        Returns:
            The ratio and its interval at `probe.LEVEL`.
        """
        ratio = cast("float", Seeds.ratio(scores, error))
        freedom = len(scores) - 1
        tail = (1.0 - probe.LEVEL) / 2.0
        low = ratio * math.sqrt(freedom / stats.chi2.ppf(1.0 - tail, freedom))
        high = ratio * math.sqrt(freedom / stats.chi2.ppf(tail, freedom))
        return probe.Interval(estimate=ratio, low=low, high=high)

    @staticmethod
    def disagreement(
        inputs: diagnostics.Input, predictions: list[numpy.ndarray]
    ) -> float:
        """How much the seed models disagree, row by row.

        Args:
            inputs: The evaluation data.
            predictions: Each seed model's predictions.

        Returns:
            For classification the mean over model pairs of the share of
            rows labelled differently; for regression the mean row
            deviation of the predictions over the target's deviation.
        """
        stack = numpy.vstack(predictions)
        if inputs.task.classification:
            pairs = [
                float(numpy.mean(stack[i] != stack[j]))
                for i in range(len(stack))
                for j in range(i + 1, len(stack))
            ]
            return float(numpy.mean(pairs))
        scale = float(numpy.std(inputs.target.to_numpy(dtype=float)))
        rows = numpy.std(stack.astype(float), axis=0, ddof=1)
        return float(rows.mean() / scale) if scale > 0 else 0.0


class Knife(probe.Probe):
    """A4: whether a one-step hyperparameter change costs real accuracy.

    Each numeric hyperparameter of the candidate (not a seed, a
    parallelism, logging or convergence setting, see `UNTUNED`) is doubled
    and halved (integers stay at least 1), the candidate is refitted with
    that one change, and its held-out metric (larger is better) is
    compared with an unchanged refit. The statistic is the largest drop
    in units of the metric's bootstrap standard error, a deterministic
    reading (low = high) held to `knife`. Catalogue id A4, reference [2]
    of ml_testing.md.

    Attributes:
        knife: Ceiling on the largest drop, 2.0 standard errors.
            Derivation: the A4 row of ml_testing.md section 2.1 ("2 x the
            bootstrap SE of the metric"); a drop beyond two standard
            errors is outside what resampling the evaluation rows explains.
        step: The factor each hyperparameter is multiplied and divided
            by, 2.0. Derivation: a one-step change on the usual log-scale
            tuning grids (powers of two or of ten fall within it).
        widest: Most one-step changes refitted, 8 (four hyperparameters
            doubled and halved, in `get_params` order). Derivation: with
            the unchanged anchor that is 9 refits, the "handful of refits"
            of the mid cost class the A4 row names; the changes left out
            are counted in `detail` (`omitted`), never dropped silently.
    """

    name = "knife"
    ids = ("A4",)
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.OPTIN
    citations = ("[2]",)
    tasks = tasks.STANDARD_TASKS
    knife: ClassVar[float] = 2.0
    step: ClassVar[float] = 2.0
    widest: ClassVar[int] = 8
    passes = widest + 1.0
    units = widest + 1

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with each hyperparameter one step away.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when the largest drop exceeds `knife` standard errors,
            pass otherwise; unassessable when the model cannot be
            refitted, has no numeric hyperparameter, or the bootstrap gave
            no error; truncated when the deadline cut the refits.
        """
        refits = Refits(inputs=inputs)
        reason = refits.refusal()
        if reason is not None:
            return self.refuse(reason)
        changes = self.changes(inputs.estimator.get_params())
        if not changes:
            return self.refuse("the model has no numeric hyperparameter")
        error = refits.error()
        if error is None or error <= 0.0:
            return self.refuse("the bootstrap gave no standard error")
        planned = 1 + len(changes[: self.widest])
        anchor = refits.gain(refits.fit({}))
        drops: list[dict[str, float | str]] = []
        for done, (name, value) in enumerate(changes[: self.widest], 1):
            worst = max((d["drop"] for d in drops), default=None)
            late = self.cutoff(
                inputs,
                done=done,
                planned=planned,
                statistic=None if worst is None else float(worst) / error,
            )
            if late is not None:
                return late
            gain = refits.gain(refits.fit({name: value}))
            drops.append({"parameter": name, "drop": anchor - gain})
        worst = max(float(d["drop"]) for d in drops) / error
        return self.decide(
            probe.Interval(estimate=worst, low=worst, high=worst),
            verdict.Ceiling(name="knife", value=self.knife),
            {
                "error": error,
                "changes": drops,
                "omitted": max(len(changes) - self.widest, 0),
            },
        )

    def changes(self, params: Mapping[str, object]) -> list[tuple[str, float]]:
        """Every one-step change of a numeric, tuned hyperparameter.

        Args:
            params: The candidate's `get_params(deep=True)`.

        Returns:
            (name, value) pairs: each numeric parameter multiplied and then
            divided by `step`, integers rounded and kept at least 1.
        """
        found: list[tuple[str, float]] = []
        for name, value in params.items():
            if name.split("__")[-1] in UNTUNED:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if value <= 0:
                continue
            for moved in (value * self.step, value / self.step):
                number = (
                    max(1, round(moved)) if isinstance(value, int) else moved
                )
                if number != value:
                    found.append((name, number))
        return found
