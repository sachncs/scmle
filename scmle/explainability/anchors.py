"""Rule and recourse explanations, checked on rows they were not built on.

`Anchors` is an in-house version of the anchors of Ribeiro et al.: a
greedy beam (width one) adds the quartile predicate of the explained row
that most raises the share of development rows satisfying the rule whose
prediction matches. alibi and anchor-exp cannot be installed on the
supported Python (ml_testing.md section 4.1). `Precision` (H22) scores the
rules on fresh evaluation rows.

`Validity` (H23) and `Retrained` (H24) check the counterfactuals of the
existing `counterfactual.Recourse` search: re-scored by the serialised
model with immutable columns untouched, and re-scored by refits on
bootstrap resamples of the development rows (plan/research/ml_testing.md
section 2.8). `recourse.Manipulable` (H25) reuses the same search.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import neighbors

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import counterfactual
from scmle.explainability import surrogate

logger = logging.getLogger(__name__)

# Quantiles that cut each column into the predicates of a rule (quartiles,
# the discretisation of the anchors reference implementation).
QUARTILES = (0.25, 0.5, 0.75)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rule:
    """An anchor: interval predicates on some columns.

    Attributes:
        bounds: Column to its (exclusive low, inclusive high) interval.
        precision: Share of selection rows satisfying the rule whose
            prediction matches the explained row's.
        coverage: Share of selection rows satisfying the rule.
    """

    bounds: Mapping[str, tuple[float, float]]
    precision: float
    coverage: float

    def holds(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Which rows satisfy the rule.

        Args:
            frame: Rows to test.

        Returns:
            One boolean per row; all True for an empty rule.
        """
        mask = numpy.ones(len(frame), dtype=bool)
        for column, (low, high) in self.bounds.items():
            values = frame[column].to_numpy(dtype=float)
            mask &= (values > low) & (values <= high)
        return mask


class Anchors:
    """Greedy anchor search over quartile predicates.

    Attributes:
        pool: Selection rows (the development rows).
        labels: The model's prediction of each selection row.
        edges: Per column, the quartile cut points with infinite ends.
        target: Selection precision at which the search stops.
        minimum: Fewest selection rows a rule must keep.
    """

    def __init__(
        self,
        predict: Callable[[pandas.DataFrame], numpy.ndarray],
        pool: pandas.DataFrame,
        columns: Sequence[str],
        *,
        target: float,
        minimum: int,
    ) -> None:
        """Binds the search to a model and its selection rows.

        Args:
            predict: Maps rows to predicted labels.
            pool: Selection rows.
            columns: Columns a predicate may restrict.
            target: Selection precision at which the search stops.
            minimum: Fewest selection rows a rule must keep.
        """
        self.pool = pool.reset_index(drop=True)
        self.labels = numpy.asarray(predict(self.pool))
        self.edges = {
            column: numpy.r_[
                -numpy.inf,
                numpy.unique(numpy.quantile(self.pool[column], QUARTILES)),
                numpy.inf,
            ]
            for column in columns
        }
        self.target = target
        self.minimum = minimum

    def predicate(self, column: str, value: float) -> tuple[float, float]:
        """The quartile interval holding a value.

        Args:
            column: The column.
            value: The explained row's value.

        Returns:
            The (exclusive low, inclusive high) interval.
        """
        edges = self.edges[column]
        step = int(numpy.searchsorted(edges, value, side="left"))
        step = min(max(step, 1), len(edges) - 1)
        return float(edges[step - 1]), float(edges[step])

    def search(self, row: pandas.Series, label: Any) -> Rule:
        """Builds the anchor of one row.

        Args:
            row: The explained row.
            label: Its predicted label.

        Returns:
            The rule at which the precision reached `target`, or the most
            precise one found when no predicate could raise it further.
        """
        bounds: dict[str, tuple[float, float]] = {}
        rule = self.measure(bounds, label)
        while rule.precision < self.target:
            trials = [
                self.measure(
                    {**bounds, column: self.predicate(column, row[column])},
                    label,
                )
                for column in self.edges
                if column not in bounds
            ]
            kept = [
                t for t in trials if t.coverage * len(self.pool) >= self.minimum
            ]
            if not kept:
                break
            best = max(kept, key=lambda t: (t.precision, t.coverage))
            if best.precision <= rule.precision:
                break
            bounds, rule = dict(best.bounds), best
        return rule

    def measure(
        self, bounds: Mapping[str, tuple[float, float]], label: Any
    ) -> Rule:
        """Scores a candidate rule on the selection rows.

        Args:
            bounds: The candidate predicates.
            label: The explained row's predicted label.

        Returns:
            The rule with its selection precision and coverage.
        """
        shell = Rule(bounds=dict(bounds), precision=0.0, coverage=0.0)
        mask = shell.holds(self.pool)
        kept = int(mask.sum())
        precision = float((self.labels[mask] == label).mean()) if kept else 0.0
        return Rule(
            bounds=dict(bounds),
            precision=precision,
            coverage=kept / len(self.pool),
        )


class Precision(surrogate.Examiner):
    """H22: anchor precision on fresh rows.

    Each sampled evaluation row gets an anchor (`Anchors`) built on the
    development rows. An anchor whose selection precision reached
    `target` claims that precision; its precision is then measured on the
    evaluation rows that were not explained and satisfy the rule. The
    statistic is the pooled fresh precision of the claimed anchors, with a
    bootstrap interval over the claimed anchors: one fresh row satisfies
    many anchors, so pooled rows are not independent trials and a
    Clopper-Pearson interval over them would be too narrow. The count of
    claims and the mean
    selection precision and coverage are reported. Precision that does not
    transfer (the model leans on a column the anchor leaves free, and that
    column moved between development and evaluation) fails. Ribeiro et al.;
    ml_testing.md section 2.8 row H22, reference [163].

    Attributes:
        count: Evaluation rows explained, 60: the interval resamples the
            claimed anchors, and with most rows claimed some 40 to 60
            clusters keep the half-width near 0.05 at a fresh precision of
            0.9, where 20 rows left it near 0.12.
        target: Selection precision at which a search stops, 0.95 (the
            anchors default tau).
        minimum: Fewest selection rows a rule keeps, 20: a precision of
            0.95 then rests on at least nineteen agreeing rows.
        tau: Floor on the fresh precision, 0.95, the precision the
            anchors claim.
        fewest: Fewest claimed anchors the interval rests on, 5: n
            anchors give C(2n - 1, n) distinct resamples, 126 for five but
            35 for four, under the `probe.FEWEST` (40) a percentile
            interval needs.
    """

    name = "anchors"
    ids = ("H22",)
    cost = verdict.Cost.OPTIN
    citations = ("[163]",)
    tasks = diagnostics.CLASSIFICATION
    count = 60
    target: ClassVar[float] = 0.95
    minimum: ClassVar[int] = 20
    tau: ClassVar[float] = 0.95
    fewest: ClassVar[int] = 5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Builds anchors on development rows and scores them on fresh ones.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The pooled fresh precision against `tau`; unassessable when no
            fresh row satisfies a claimed anchor or fewer than `fewest`
            anchors are claimed.
        """
        if inputs.reference is None:
            return self.refuse("no development rows to build anchors on")
        columns = self.columns(inputs)
        if not columns:
            return self.refuse("no numeric column to anchor on")
        predict = inputs.estimator.predict
        search = Anchors(
            predict,
            inputs.reference,
            columns,
            target=self.target,
            minimum=self.minimum,
        )
        chosen = self.positions(inputs, self.count)
        fresh = inputs.features.drop(index=inputs.features.index[chosen])
        guessed = numpy.asarray(predict(fresh))
        labels = numpy.asarray(predict(inputs.features.iloc[chosen]))
        successes, trials, claims = [], [], []
        selection, coverage = [], []
        for done, position in enumerate(chosen):
            cut = self.cutoff(inputs, done=done, planned=len(chosen))
            if cut is not None:
                return cut
            rule = search.search(inputs.features.iloc[position], labels[done])
            selection.append(rule.precision)
            coverage.append(rule.coverage)
            if rule.precision < self.target:
                continue
            mask = rule.holds(fresh)
            claims.append(position)
            successes.append(int((guessed[mask] == labels[done]).sum()))
            trials.append(int(mask.sum()))
        detail = {
            "claimed": len(claims),
            "rows": len(chosen),
            "selection": float(numpy.mean(selection)),
            "coverage": float(numpy.mean(coverage)),
            "trials": int(sum(trials)),
        }
        if sum(trials) == 0:
            return self.refuse(
                "no fresh row satisfies a claimed anchor", detail
            )
        if len(claims) < self.fewest:
            return self.refuse(
                f"fewer than {self.fewest} claimed anchors for an interval",
                detail,
            )
        statistic = functools.partial(
            self.pooled, numpy.asarray(successes), numpy.asarray(trials)
        )
        return self.decide(
            probe.Interval.resample(
                self.narrow(inputs, numpy.asarray(claims)), statistic
            ),
            verdict.Floor(name="tau", value=self.tau),
            detail,
        )

    @staticmethod
    def pooled(
        successes: numpy.ndarray,
        trials: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """The pooled fresh precision of some claimed anchors.

        Args:
            successes: Fresh rows agreeing with each anchor's prediction.
            trials: Fresh rows satisfying each anchor.
            positions: Resampled positions of claimed anchors.

        Returns:
            Agreeing over satisfying rows, None when none satisfies.
        """
        total = int(trials[positions].sum())
        if total == 0:
            return None
        return int(successes[positions].sum()) / total


class Searching(surrogate.Examiner):
    """Base of the counterfactual checks: search rejected rows.

    The existing `counterfactual.Recourse` greedy search runs on a sample
    of evaluation rows the model rejects (predicts other than the positive
    class), over the numeric columns that are not sensitive. It declares
    no catalogue ids, so it is not registered.

    Attributes:
        margin: Positive-class probability past one half a counterfactual
            must reach; 0 accepts any positive prediction.
    """

    tasks = diagnostics.BINARY_ONLY
    count = 20
    margin: ClassVar[float] = 0.0

    def actionable(self, inputs: diagnostics.Input) -> list[str]:
        """The columns the search may change.

        Args:
            inputs: The evaluation data and its sensitive columns.

        Returns:
            The numeric columns that are not sensitive.
        """
        return [c for c in self.columns(inputs) if c not in inputs.sensitive]

    def progress(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """The positive-class probability of each row.

        Args:
            inputs: The diagnostic input holding the estimator.
            frame: Rows to score.

        Returns:
            The probability of `inputs.positive`.
        """
        classes = list(inputs.estimator.classes_)
        found = numpy.asarray(inputs.estimator.predict_proba(frame))
        return found[:, classes.index(inputs.positive)]

    def reached(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Whether each row is predicted positive with the margin.

        Args:
            inputs: The diagnostic input holding the estimator.
            frame: Rows to score.

        Returns:
            One boolean per row.
        """
        positive = (
            numpy.asarray(inputs.estimator.predict(frame)) == inputs.positive
        )
        return positive & (self.progress(inputs, frame) >= 0.5 + self.margin)

    def blocker(self, inputs: diagnostics.Input) -> str:
        """Why the search cannot run, if it cannot.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The named reason, or "" when the search can run.
        """
        if inputs.reference is None:
            return "no development rows to draw changes from"
        if not hasattr(inputs.estimator, "predict_proba"):
            return "the estimator gives no class probabilities"
        if not self.actionable(inputs):
            return "no actionable numeric column"
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        if not (predicted != inputs.positive).any():
            return "the model rejects no evaluation row"
        return ""

    def development(self, inputs: diagnostics.Input) -> pandas.DataFrame:
        """The development rows a search draws its changes from.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            `inputs.reference`.

        Raises:
            ScmleError: If there are none; `blocker` refuses that case
                before any search, so reaching it is a bug.
        """
        if inputs.reference is None:
            logger.error("a counterfactual search ran without development rows")
            raise errors.ScmleError(
                "a counterfactual search ran without development rows"
            )
        return inputs.reference

    def rejected(self, inputs: diagnostics.Input) -> numpy.ndarray:
        """A seeded sample of the evaluation rows the model rejects.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            At most `count` positions, sorted.
        """
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        rejected = numpy.flatnonzero(predicted != inputs.positive)
        rng = numpy.random.default_rng(inputs.seed)
        return numpy.sort(
            rng.choice(rejected, min(self.count, len(rejected)), replace=False)
        )

    def engine(self, inputs: diagnostics.Input) -> counterfactual.Recourse:
        """The greedy recourse search over the actionable columns.

        Args:
            inputs: The fitted candidate and development data.

        Returns:
            The search, its candidate values drawn from the development
            rows.
        """
        return counterfactual.Recourse(
            functools.partial(self.progress, inputs),
            functools.partial(self.reached, inputs),
            inputs.estimator.predict,
            self.development(inputs),
            self.actionable(inputs),
        )

    def gather(self, inputs: diagnostics.Input) -> "Harvest":
        """Searches a counterfactual for each sampled rejected row.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The counterfactuals found with their rows' positions, and the
            verdict that stopped the search (a refusal or a deadline cut).
        """
        blocked = self.blocker(inputs)
        if blocked:
            return Harvest(stop=self.refuse(blocked))
        chosen = self.rejected(inputs)
        search = self.engine(inputs)
        found, positions = [], []
        for done, position in enumerate(chosen):
            cut = self.cutoff(inputs, done=done, planned=len(chosen))
            if cut is not None:
                return Harvest(stop=cut)
            result = search.search(inputs.features.iloc[position].to_dict())
            if result.found:
                found.append(result)
                positions.append(int(position))
        if not found:
            return Harvest(stop=self.refuse("no counterfactual was found"))
        return Harvest(found=tuple(found), positions=tuple(positions))

    def frame(
        self, inputs: diagnostics.Input, harvest: "Harvest"
    ) -> pandas.DataFrame:
        """The counterfactual rows, in the evaluation columns' order.

        Args:
            inputs: The evaluation data.
            harvest: The counterfactuals found.

        Returns:
            One row per counterfactual.
        """
        frame = pandas.DataFrame([dict(c.row) for c in harvest.found])
        return frame[list(inputs.features.columns)]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Harvest:
    """The counterfactuals of the sampled rejected rows.

    Attributes:
        found: The counterfactuals found.
        positions: The evaluation position of each one's original row.
        stop: The verdict that stopped the search (a refusal or a deadline
            cut), None when it finished.
    """

    found: tuple[counterfactual.Counterfactual, ...] = ()
    positions: tuple[int, ...] = ()
    stop: verdict.Verdict | None = None


class Validity(Searching):
    """H23: counterfactual validity, immutables and plausibility.

    Every counterfactual found is re-scored by the model after a joblib
    round trip (`probe.Stored.reload`, the serialised model a deployment
    loads) and checked for changes to immutable (sensitive) columns; the
    statistic is the share that fails either check, held exactly to
    `invalid` with its
    Clopper-Pearson interval. Proximity (mean cost), sparsity (mean
    changes) and implausibility (share a local outlier factor fitted on
    the development rows flags) are reported. Mothilal et al.;
    ml_testing.md section 2.8 row H23, reference [164].

    Attributes:
        invalid: Ceiling on the failing share, 0: a counterfactual that
            does not flip the deployed model or touches an immutable
            column is a wrong answer, so the check is exact.
    """

    name = "validity"
    ids = ("H23",)
    cost = verdict.Cost.MID
    citations = ("[164]",)
    invalid: ClassVar[float] = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches counterfactuals and re-checks each one.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The failing share against `invalid`.
        """
        harvest = self.gather(inputs)
        if harvest.stop is not None:
            return harvest.stop
        found = harvest.found
        loaded = probe.Stored(estimator=inputs.estimator).reload()
        frame = self.frame(inputs, harvest)
        stale = numpy.asarray(loaded.predict(frame)) != inputs.positive
        touched = numpy.array(
            [
                any(
                    c.row[s] != c.original[s]
                    for s in inputs.sensitive
                    if s in c.row
                )
                for c in found
            ]
        )
        failures = int((stale | touched).sum())
        numeric = self.columns(inputs)
        reference = self.development(inputs)
        spread = reference[numeric].std().replace(0.0, 1.0)
        detector = neighbors.LocalOutlierFactor(novelty=True)
        detector.fit((reference[numeric] / spread).to_numpy(dtype=float))
        outlying = (
            detector.predict((frame[numeric] / spread).to_numpy(dtype=float))
            == -1
        )
        return self.decide(
            probe.Interval.exact(failures, len(found)),
            verdict.Ceiling(name="invalid", value=self.invalid),
            {
                "found": len(found),
                "stale": int(stale.sum()),
                "touched": int(touched.sum()),
                "distance": float(numpy.mean([c.distance for c in found])),
                "edits": float(numpy.mean([c.edits for c in found])),
                "implausible": float(outlying.mean()),
            },
        )


class Retrained(Searching):
    """H24: counterfactual robustness to retraining.

    Counterfactuals are searched with a `margin` past the decision
    boundary, then re-scored by `refits` copies of the candidate refitted
    on bootstrap resamples of the development rows. The statistic is the
    share of (counterfactual, refit) pairs no longer predicted positive,
    with a bootstrap interval over the counterfactuals: the refits of one
    counterfactual are not independent trials, so a Clopper-Pearson
    interval over pairs would be too narrow. A minimum-distance search
    (margin 0) lands on the boundary and is invalidated by a small refit
    shift.
    Upadhyay et al.; ml_testing.md section 2.8 row H24, reference [165].

    Attributes:
        margin: Probability past one half the search must reach, 0.1:
            a refit on a bootstrap resample moves a well-specified model's
            probabilities by a few hundredths, so a tenth clears it.
        refits: Bootstrap refits, 3.
        invalid: Ceiling on the invalidation share, 0.10. Derivation: at
            most one recourse in ten broken by an ordinary refit, the
            false-alarm bar `alarm` of section 0; kept a variable.
        fewest: Fewest counterfactuals the interval rests on, 5 (as
            `Precision.fewest`).
    """

    name = "retraining"
    ids = ("H24",)
    cost = verdict.Cost.OPTIN
    citations = ("[165]",)
    margin = 0.1
    refits: ClassVar[int] = 3
    invalid: ClassVar[float] = 0.10
    fewest: ClassVar[int] = 5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches counterfactuals and re-scores them under refits.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The invalidation share against `invalid`; unassessable without
            development labels or with fewer than `fewest` counterfactuals.
        """
        if inputs.labels is None:
            return self.refuse("no development labels to refit on")
        harvest = self.gather(inputs)
        if harvest.stop is not None:
            return harvest.stop
        found = len(harvest.found)
        if found < self.fewest:
            return self.refuse(
                f"fewer than {self.fewest} counterfactuals for an interval",
                {"found": found},
            )
        frame = self.frame(inputs, harvest)
        rng = numpy.random.default_rng(inputs.seed)
        broken = numpy.zeros(found)
        reference = self.development(inputs)
        size = len(reference)
        for done in range(self.refits):
            cut = self.cutoff(inputs, done=done, planned=self.refits)
            if cut is not None:
                return cut
            drawn = rng.integers(0, size, size)
            refit = self.refit(
                inputs,
                reference.iloc[drawn].reset_index(drop=True),
                inputs.labels.iloc[drawn].reset_index(drop=True),
            )
            if refit is None:
                return self.refuse("the estimator cannot be cloned to refit")
            broken += numpy.asarray(refit.predict(frame)) != inputs.positive
        share = broken / self.refits
        narrow = self.narrow(inputs, numpy.asarray(harvest.positions))
        return self.decide(
            probe.Interval.resample(
                narrow, functools.partial(self.average, share)
            ),
            verdict.Ceiling(name="invalid", value=self.invalid),
            {"found": found, "margin": self.margin, "refits": self.refits},
        )
