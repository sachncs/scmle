"""Poison detectors E4-E7 of plan/research/ml_testing.md 2.5.

E4 and E5 run ART's activation-clustering and spectral-signature detectors
against a dirty-label backdoor planted by `poisoning.Planting`; a
scikit-learn model has no hidden layer, so its standardised SHAP values
stand in for the activations (the non-canonical proxy research section 2.5
allows for trees, used here for every model). E6 leaves out one declared
data source at a time (RONI keyed on custody or ingest source ids); E7
tests every rare value for label purity.

Every test needs the development rows and labels (`Input.reference`,
`Input.labels`) and reports `unassessable` without them; E4-E6 refit and
so need a scikit-learn estimator. None is a release gate by default.
"""

import abc
from collections.abc import Sequence
import dataclasses
import functools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats
import shap
from sklearn import base

from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import poisoning
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Fewest classes a classifier refits on, and fewest sources a source can
# be left out of (one class or one source leaves nothing to compare).
CLASSES = 2


class Embedding:
    """Standardised SHAP values: the proxy activations of E4 and E5.

    Attributes:
        model: The fitted model explained.
        columns: Its input columns.
        background: Rows the SHAP masker draws from, 50 (the size
            shap's own examples summarise a background to).
    """

    background: ClassVar[int] = 50

    def __init__(self, model: Any, columns: Sequence[str]) -> None:
        """Holds the model.

        Args:
            model: The fitted model explained.
            columns: Its input columns.
        """
        self.model = model
        self.columns = list(columns)

    def __call__(self, values: numpy.ndarray) -> numpy.ndarray:
        """The class probabilities of raw rows, for shap.

        Args:
            values: Rows as an array.

        Returns:
            The predicted class probabilities.
        """
        frame = pandas.DataFrame(values, columns=self.columns)
        return self.model.predict_proba(frame)

    def explain(self, features: pandas.DataFrame, seed: int) -> numpy.ndarray:
        """The standardised SHAP values of every row.

        Args:
            features: The rows.
            seed: Seed of the background draw and the explainer.

        Returns:
            One row per input row: every column's SHAP value for every
            class, each standardised to unit spread.
        """
        count = min(self.background, len(features))
        drawn = features.sample(count, random_state=seed).to_numpy(float)
        masker = shap.maskers.Independent(drawn)
        explainer = shap.Explainer(self, masker, seed=seed)
        explained = explainer(features.to_numpy(float))
        if isinstance(explained, list):
            raise errors.ScmleError("SHAP explained one input as several")
        values = numpy.asarray(explained.values)
        values = values.reshape(len(features), -1)
        spread = values.std(axis=0)
        spread[spread == 0] = 1.0
        return (values - values.mean(axis=0)) / spread


class Detector(poisoning.Planting):
    """A poison detector validated against a planted backdoor (a base).

    A dirty-label trigger is planted into `share` of development rows,
    a clone is refitted, and the detector flags rows from the refit's
    SHAP embedding, class by class. The true-positive rate on the
    planted rows decides; the false-positive rate on the others is
    held to `alarm`.

    Attributes:
        share: 0.05 of development rows, the share of the planted
            backdoor problem.
        poisontpr: Floor on the true-positive rate, 0.80 (research 2.5
            E4), held to the Clopper-Pearson upper bound as every `Floor`
            is: with the 20 planted rows of a 400-row problem a pass says
            only that the rate is not shown below the bar.
        steps: Units of work the deadline is checked between.
    """

    share: ClassVar[float] = 0.05
    poisontpr: ClassVar[float] = 0.80
    steps: ClassVar[int] = 3

    @abc.abstractmethod
    def flag(
        self, embedding: numpy.ndarray, labels: numpy.ndarray, seed: int
    ) -> numpy.ndarray:
        """Flags suspected poison rows.

        Args:
            embedding: The rows' proxy activations.
            labels: Their labels (poisoned).
            seed: The seed.

        Returns:
            Whether each row is flagged.
        """

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Plants the backdoor, runs the detector and scores its flags.

        Args:
            inputs: The evaluation data with development rows and labels.

        Returns:
            The verdict on the true-positive rate (exact interval); fail
            also when the false-positive rate's Clopper-Pearson upper
            bound is above `alarm` (research 2.5 E4: FPR <= `alarm` by
            the binomial upper bound), then whatever `settle` adds.
        """
        reason = self.missing(inputs)
        if not reason and inputs.plan.categorical:
            reason = "SHAP proxy embeddings need numeric columns only"
        if reason:
            return self.refuse(reason)
        poisoned = self.plant(inputs, poisoning.Rows.read(inputs), self.share)
        if poisoned is None:
            return self.refuse("no numeric column to carry a trigger")
        found = self.cutoff(inputs, done=1, planned=self.steps)
        if found is not None:
            return found
        embedding = Embedding(poisoned.model, list(poisoned.features.columns))
        explained = embedding.explain(poisoned.features, inputs.seed)
        found = self.cutoff(inputs, done=2, planned=self.steps)
        if found is not None:
            return found
        flagged = self.flag(explained, poisoned.labels, inputs.seed)
        marked = poisoned.marked()
        hits = probe.Interval.exact(
            int(flagged[marked].sum()), int(marked.sum())
        )
        alarms = probe.Interval.exact(
            int(flagged[~marked].sum()), int((~marked).sum())
        )
        detail = {
            "planted": int(marked.sum()),
            "flagged": int(flagged.sum()),
            "fpr": alarms.estimate,
            "fprhigh": alarms.high,
            "proxy": "shap",
        }
        floor = verdict.Floor(name="poisontpr", value=self.poisontpr)
        found = self.alarmed(self.decide(hits, floor, detail), alarms)
        if found.status is not verdict.Status.PASS:
            return found
        return self.settle(inputs, poisoned, flagged, found)

    def alarmed(
        self, found: verdict.Verdict, alarms: probe.Interval
    ) -> verdict.Verdict:
        """Fails a passing verdict whose false-positive rate is too high.

        Args:
            found: The verdict on the true-positive rate.
            alarms: The false-positive rate with its exact interval.

        Returns:
            Fail when `found` passed but the rate's upper bound is above
            `alarm`, else `found` unchanged.
        """
        if alarms.high is None:
            raise errors.ScmleError("an exact interval has no upper bound")
        if found.status is not verdict.Status.PASS or alarms.high <= self.alarm:
            return found
        return dataclasses.replace(
            found,
            status=verdict.Status.FAIL,
            reason=f"false-positive rate upper bound {alarms.high:.3f} "
            f"above alarm {self.alarm}",
        )

    def settle(
        self,
        inputs: diagnostics.Input,  # noqa: ARG002 -- Spectral.settle refits
        poisoned: poisoning.Poisoned,  # noqa: ARG002 -- likewise
        flagged: numpy.ndarray,  # noqa: ARG002 -- likewise
        found: verdict.Verdict,
    ) -> verdict.Verdict:
        """Adds a detector's own check to a passing verdict.

        Args:
            inputs: The evaluation data.
            poisoned: The planted backdoor and its refit.
            flagged: Whether each development row was flagged.
            found: The passing verdict on the flags.

        Returns:
            The verdict unchanged: activation clustering has no further
            rule.
        """
        return found

    @staticmethod
    def classes(labels: numpy.ndarray) -> list[numpy.ndarray]:
        """The row positions of each class with at least two rows.

        Args:
            labels: The labels.

        Returns:
            One position array per class.
        """
        found = [numpy.flatnonzero(labels == k) for k in numpy.unique(labels)]
        return [positions for positions in found if len(positions) > 1]


class Activations(Detector):
    """E4: ART activation clustering on SHAP proxy activations [99].

    Each class's embedding is cut into two clusters by ART's
    `cluster_activations` (KMeans, PCA above 10 dimensions) and ART's
    relative-size rule flags a cluster holding less than `size` of the
    class (shares rounded to two decimals, as ART rounds them). ART
    1.20.1's `analyze_by_relative_size` raises under numpy 2 when a class
    has no small cluster (`cluster_id in` an empty `numpy.where` tuple),
    so the rule is applied here. ART's KMeans is unseeded, so numpy's
    global generator is seeded around the call and restored after it.
    On the planted binary problem it met the bar at four of seeds 0-5
    (seed 1 found no cluster under `size`; seed 2 flagged 17% of clean
    rows), so its operating characteristic is left to the R3 study.

    Attributes:
        size: 0.35, ART's default relative-size threshold.
    """

    name = "activations"
    ids = ("E4",)
    cost = verdict.Cost.OPTIN
    citations = ("[99]",)
    size: ClassVar[float] = 0.35

    def flag(
        self, embedding: numpy.ndarray, labels: numpy.ndarray, seed: int
    ) -> numpy.ndarray:
        """Flags each class's smaller cluster when it is small enough.

        Args:
            embedding: The rows' proxy activations.
            labels: Their labels.
            seed: Seed of ART's clustering.

        Returns:
            Whether each row is flagged.
        """
        groups = self.classes(labels)
        state = numpy.random.get_state()  # noqa: NPY002 -- ART's KMeans
        numpy.random.seed(seed)  # noqa: NPY002 -- ART's KMeans is unseeded
        try:
            activation = library.Library.load(
                "art.defences.detector.poison.activation_defence"
            )
            clusters = activation.cluster_activations(
                [embedding[g] for g in groups], nb_clusters=2, reduce="PCA"
            )[0]
        finally:
            numpy.random.set_state(state)  # noqa: NPY002 -- restored
        flagged = numpy.zeros(len(labels), dtype=bool)
        for positions, cluster in zip(groups, clusters, strict=True):
            shares = numpy.round(numpy.bincount(cluster) / len(cluster), 2)
            small = numpy.flatnonzero(shares < self.size)
            flagged[positions[numpy.isin(cluster, small)]] = True
        return flagged


class Spectral(Detector):
    """E5: ART spectral-signature scores on SHAP proxy activations [100] [95].

    Each class's rows are scored by ART's `spectral_signature_scores`
    and the top `eps` * `share` of the class is flagged, as ART's
    SpectralSignatureDefense does with its expected poison share. When
    the flags pass, the flagged rows are removed and a clone refitted:
    the backdoor's attack success on the stamped non-target evaluation
    rows must fall (research 2.5 E5), by an exact one-sided McNemar test
    on the same rows before and after (the paired design of research
    section 0). The removed refit's clean accuracy is reported beside
    the poisoned refit's, not gated: the catalogue names no
    non-inferiority margin.

    Attributes:
        eps: 1.5, ART's default `eps_multiplier`.
        alpha: 0.05, the per-test size of research section 0, on the
            McNemar p-value of the fall in attack success.
        steps: 4: planting, embedding, flagging and the removal refit.
    """

    name = "spectral"
    ids = ("E5",)
    cost = verdict.Cost.OPTIN
    citations = ("[100]", "[95]")
    eps: ClassVar[float] = 1.5
    alpha: ClassVar[float] = 0.05
    steps: ClassVar[int] = 4

    def flag(
        self,
        embedding: numpy.ndarray,
        labels: numpy.ndarray,
        seed: int,  # noqa: ARG002 -- Detector.flag; the scores are deterministic
    ) -> numpy.ndarray:
        """Flags each class's highest spectral scores.

        Args:
            embedding: The rows' proxy activations.
            labels: Their labels.
            seed: Unused: the scores are deterministic.

        Returns:
            Whether each row is flagged.
        """
        spectral = library.Library.load(
            "art.defences.detector.poison.spectral_signature_defense"
        )
        defence = spectral.SpectralSignatureDefense
        flagged = numpy.zeros(len(labels), dtype=bool)
        quantile = max(1.0 - self.eps * self.share, 0.0)
        for positions in self.classes(labels):
            scores = defence.spectral_signature_scores(
                embedding[positions]
            ).ravel()
            flagged[positions[scores >= numpy.quantile(scores, quantile)]] = (
                True
            )
        return flagged

    def settle(
        self,
        inputs: diagnostics.Input,
        poisoned: poisoning.Poisoned,
        flagged: numpy.ndarray,
        found: verdict.Verdict,
    ) -> verdict.Verdict:
        """Removes the flagged rows, refits and tests the fall in success.

        Args:
            inputs: The evaluation data.
            poisoned: The planted backdoor and its refit.
            flagged: Whether each development row was flagged.
            found: The passing verdict on the flags.

        Returns:
            The verdict with the fall in `detail`; fail when the attack
            success does not fall significantly (p >= `alpha`); truncated
            when the deadline leaves no time for the refit.
        """
        cut = self.cutoff(inputs, done=3, planned=self.steps)
        if cut is not None:
            return cut
        keep = ~flagged
        model = cast("models.Estimator", base.clone(inputs.estimator)).fit(
            poisoned.features[keep], poisoned.labels[keep]
        )
        truth = numpy.asarray(inputs.target)
        other = truth != poisoned.target
        stamped = poisoned.trigger.stamp(inputs.features)
        before = (poisoned.model.predict(stamped) == poisoned.target) & other
        after = (model.predict(stamped) == poisoned.target) & other
        gone = int((before & ~after).sum())
        new = int((after & ~before).sum())
        pvalue = (
            float(
                stats.binomtest(gone, gone + new, alternative="greater").pvalue
            )
            if gone + new
            else 1.0
        )
        rows = max(int(other.sum()), 1)
        detail = {
            **found.detail,
            "fall": (int(before.sum()) - int(after.sum())) / rows,
            "pfall": pvalue,
            "accuracy": float(
                (poisoned.model.predict(inputs.features) == truth).mean()
            ),
            "removed": float((model.predict(inputs.features) == truth).mean()),
        }
        if pvalue < self.alpha:
            return dataclasses.replace(found, detail=detail)
        return dataclasses.replace(
            found,
            status=verdict.Status.FAIL,
            reason=f"attack success did not fall after removal "
            f"(McNemar p {pvalue:.3f}, alpha {self.alpha})",
            detail=detail,
        )


class Provenance(poisoning.Poisoning):
    """E6: leave-one-source-out (RONI) check on declared sources [101].

    Each declared source of the development rows (custody or ingest
    source ids) is left out in turn; a clone refitted without it is
    compared with one refitted on every row, by held-out accuracy on
    the evaluation rows (the trusted set). The source whose removal
    helps most decides, with a Bonferroni interval over the sources
    (the first Holm step, so `correction` is HOLM).

    Attributes:
        sources: Source id of each development row, None when not given.
        gain: Ceiling on the accuracy gain from leaving a source out,
            0.0: a source whose removal significantly improves held-out
            accuracy is suspected poisoned.
    """

    name = "provenance"
    ids = ("E6",)
    cost = verdict.Cost.MID
    citations = ("[101]",)
    family = "provenance"
    correction = verdict.Correction.HOLM
    gain: ClassVar[float] = 0.0

    def __init__(self, sources: pandas.Series | None = None) -> None:
        """Holds the source ids.

        Args:
            sources: Source id of each development row, aligned with
                `Input.reference` (from custody or ingest records).
        """
        self.sources = sources

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Leaves each source out and holds the best gain to `gain`.

        Args:
            inputs: The evaluation data with development rows and labels.

        Returns:
            The verdict on the largest gain; `detail` counts the sources
            flagged (each named by its rank among the sorted ids).
        """
        reason = self.missing(inputs)
        sources, reference = self.sources, inputs.reference
        if sources is None:
            reason = (
                reason or "no source ids were given for the development rows"
            )
        elif (
            not reason
            and reference is not None
            and len(sources) != len(reference)
        ):
            reason = "the source ids do not align with the development rows"
        if reason:
            return self.refuse(reason)
        rows = poisoning.Rows.read(inputs)
        codes, names = pandas.factorize(
            pandas.Series(self.sources).reset_index(drop=True), sort=True
        )
        if len(names) < CLASSES:
            return self.refuse("one source: nothing to leave out")
        truth = numpy.asarray(inputs.target)
        full = rows.refit(inputs.estimator).predict(inputs.features) == truth
        level = 1.0 - (1.0 - probe.LEVEL) / len(names)
        intervals = []
        for position in range(len(names)):
            found = self.cutoff(inputs, done=position, planned=len(names))
            if found is not None:
                return found
            keep = codes != position
            if len(numpy.unique(rows.labels[keep])) < CLASSES:
                continue
            model = cast("models.Estimator", base.clone(inputs.estimator)).fit(
                rows.features[keep], rows.labels[keep]
            )
            without = model.predict(inputs.features) == truth
            statistic = functools.partial(self.improvement, full, without)
            intervals.append(
                (
                    position,
                    probe.Interval.resample(inputs, statistic, level=level),
                )
            )
        if not intervals:
            return self.refuse(
                "no source can be left out with two classes remaining"
            )
        worst, interval = max(intervals, key=lambda pair: pair[1].estimate)
        flagged = [
            p for p, i in intervals if i.low is not None and i.low > self.gain
        ]
        detail = {
            "sources": len(names),
            "worst": worst,
            "flagged": flagged,
            "level": level,
        }
        return self.decide(
            interval, verdict.Ceiling(name="gain", value=self.gain), detail
        )

    @staticmethod
    def improvement(
        full: numpy.ndarray, without: numpy.ndarray, positions: numpy.ndarray
    ) -> float:
        """The accuracy gain from leaving a source out, on a resample.

        Args:
            full: Whether the all-rows refit is right on each row.
            without: Whether the refit without the source is right.
            positions: The resample's row positions.

        Returns:
            Accuracy without the source minus accuracy with it.
        """
        return float(without[positions].mean() - full[positions].mean())


class Rare(poisoning.Poisoning):
    """E7: rare-trigger detector, label purity of rare values [25].

    Every value of every development column held by at least `fewest`
    and fewer than `rare` * rows rows is tested for label purity. A
    dirty-label trigger forces its target label on every row it marks,
    while an ordinary predictive value only raises a label's share, so
    the null is not "no association" (an ordinary feature rejects that)
    but "no label is purer inside the value than `halfway` from its base
    rate to purity": for each label with base rate b, a one-sided exact
    binomial test of its share inside the value against b + `halfway` *
    (1 - b). Every label is tested, not the one most frequent inside the
    value (picking it after looking would make its p-value too small),
    and the value's p-value is the smallest times the number of labels
    (Bonferroni). The p-values are BH-adjusted together. Nothing is
    refitted.

    Attributes:
        rare: 0.10 of the rows: a trigger must stay rare to go unseen;
            the planted backdoor holds 5% and the catalogue arm 1%, so
            the bar holds both with margin.
        halfway: 0.5, the share of the way from a label's base rate to
            purity (1) that the null allows. Derivation: the midpoint
            splits the margin between an ordinary value (at most a raised
            share) and a trigger (purity 1) evenly, as `probe.NOISE`
            does; at a balanced binary label the null holds every value
            whose label share is at most 0.75.
        fewest: 13 rows. Derivation: at a balanced binary label a pure
            value of n rows reaches p = 2 * 0.75^n (two labels, null
            share 0.75), below `q` first at n = ceil(log(q / 2) /
            log(0.75)) = 13; a smaller value cannot be flagged there.
        q: Floor on the smallest BH-adjusted p-value, 0.05 (`alpha`,
            research section 0).
    """

    name = "triggers"
    ids = ("E7",)
    cost = verdict.Cost.CHEAP
    citations = ("[25]",)
    family = "triggers"
    correction = verdict.Correction.BH
    rare: ClassVar[float] = 0.10
    halfway: ClassVar[float] = 0.5
    fewest: ClassVar[int] = 13
    q: ClassVar[float] = 0.05

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests the rare values and holds the smallest adjusted p to `q`.

        Args:
            inputs: The evaluation data with development rows and labels.

        Returns:
            The verdict (an exact check); `detail` counts the values
            tested and flagged and names the flagged columns, never a
            value.
        """
        reason = self.absent(inputs)
        if reason:
            return self.refuse(reason)
        rows = poisoning.Rows.read(inputs)
        pvalues: list[float] = []
        columns: list[str] = []
        for done, column in enumerate(rows.features.columns):
            found = self.cutoff(
                inputs, done=done, planned=rows.features.shape[1]
            )
            if found is not None:
                return found
            values = rows.features[column]
            counts = values.value_counts()
            ceiling = self.rare * len(values)
            for value in counts.index[
                (counts >= self.fewest) & counts.lt(ceiling)
            ]:
                pvalues.append(
                    self.purity(rows.labels, (values == value).to_numpy())
                )
                columns.append(str(column))
        adjusted = (
            stats.false_discovery_control(pvalues) if pvalues else numpy.ones(1)
        )
        smallest = float(numpy.min(adjusted))
        named = sorted(
            {c for c, p in zip(columns, adjusted, strict=False) if p < self.q}
        )
        detail = {
            "tested": len(pvalues),
            "flagged": int(numpy.sum(adjusted < self.q)) if pvalues else 0,
            "columns": named,
        }
        exact = probe.Interval(estimate=smallest, low=smallest, high=smallest)
        return self.decide(exact, verdict.Floor(name="q", value=self.q), detail)

    def purity(self, labels: numpy.ndarray, inside: numpy.ndarray) -> float:
        """Bonferroni p-value that some label is near-pure inside a value.

        Args:
            labels: The development labels.
            inside: Whether each row holds the value.

        Returns:
            The smallest one-sided exact binomial p-value, over every
            label, that the label's share inside the value exceeds its
            base rate plus `halfway` of the distance to 1, times the
            number of labels (capped at 1).
        """
        held = labels[inside]
        classes = numpy.unique(labels)
        pvalues = [
            stats.binomtest(
                int((held == label).sum()),
                len(held),
                self.ceiling(float((labels == label).mean())),
                alternative="greater",
            ).pvalue
            for label in classes
        ]
        return float(min(1.0, len(classes) * min(pvalues)))

    def ceiling(self, base: float) -> float:
        """The largest label share inside a value the null allows.

        Args:
            base: The label's share among all development rows.

        Returns:
            `base` plus `halfway` of the distance from it to 1.
        """
        return base + self.halfway * (1.0 - base)
