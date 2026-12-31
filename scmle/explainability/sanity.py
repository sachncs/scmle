"""Shapley attributions and the checks that decide whether to trust them.

ml_testing.md section 2.8:

- `Shapley` (H0) [135] [136]: the global mean |phi| of each feature with
  a bootstrap interval.
- `Additivity` (H1) [135] [136]: |f(x) - (phi0 + sum phi)| in the declared
  link space, f(x) from the estimator's own API.
- `Randomization` (H7) [26]: model-parameter randomization (Adebayo et
  al.): explanations of a randomized twin must be no more like the
  original's than two randomized twins are like each other.
- `Agreement` (H15) [153]: the SHAP ranking against held-out permutation
  importance (`importance.Importance`).

`Explained` is the intermediate base every probe reading attributions
shares (these and `faithfulness`): it samples the rows, draws the
background and runs an explainer in chunks inside the deadline.
"""

import abc
import copy
import dataclasses
import itertools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import base

from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import importance
from scmle.explainability import shapley

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """The attribution of a sample of rows, possibly cut by the deadline.

    Attributes:
        attribution: The rows explained before the deadline, None if none.
        frame: The rows explained, in attribution order.
        done: Chunks explained.
        planned: Chunks planned.
    """

    attribution: shapley.Attribution | None
    frame: pandas.DataFrame
    done: int
    planned: int

    @property
    def cut(self) -> bool:
        """Whether the deadline stopped the explanation early.

        Returns:
            True when fewer chunks were explained than planned.
        """
        return self.done < self.planned

    def restrict(self, inputs: diagnostics.Input) -> diagnostics.Input:
        """The input over the explained rows only.

        Args:
            inputs: The sampled input the run explained.

        Returns:
            The input whose rows (and groups) are the explained ones, so a
            resample draws only rows with attributions.
        """
        count = len(self.frame)
        groups = inputs.groups
        return dataclasses.replace(
            inputs,
            features=self.frame,
            target=inputs.target.iloc[:count],
            groups=None if groups is None else groups.iloc[:count],
        )


class Explained(probe.Probe):
    """The intermediate base of every probe that reads attributions.

    It declares no ids, so it registers nothing. It samples at most `rows`
    evaluation rows (seeded), draws at most `background` development rows
    (evaluation rows without development data) and explains the sample in
    `chunks` parts, checking the deadline between them.

    Attributes:
        rows: Rows explained, 200. Derivation: a mean |phi| over 200 rows
            has a standard error of 1/14 of the per-row spread, while a
            permutation explainer stays a mid-cost test on 20 features.
        background: Background rows, 100. Derivation: shap's own default
            for an independent masker; the base value's Monte Carlo error
            is then 1/10 of the output's spread.
        chunks: Parts the sample is explained in, 4: the smallest report
            (one part, 50 rows) still gives a resampled interval.
        explainer: The injected explainer, None to choose one per model.
        mode: The mode a chosen explainer uses.
    """

    tasks = shapley.TASKS
    rows: ClassVar[int] = 200
    background: ClassVar[int] = 100
    chunks: ClassVar[int] = 4
    units = 4

    def __init__(
        self,
        explainer: shapley.Explainer | None = None,
        mode: shapley.Mode = shapley.Mode.INTERVENTIONAL,
    ) -> None:
        """Sets the explainer.

        Args:
            explainer: The explainer to use; None chooses one per model
                (`shapley.Explainer.choose`).
            mode: The mode of a chosen explainer.
        """
        self.explainer = explainer
        self.mode = mode

    def pick(self, inputs: diagnostics.Input) -> shapley.Explainer:
        """The explainer for the input's model and task.

        Args:
            inputs: The evaluation data.

        Returns:
            The injected explainer (seeded by whoever built it), or
            `shapley.Explainer.choose`'s, seeded with the input's seed.
        """
        if self.explainer is not None:
            return self.explainer
        return shapley.Explainer.choose(
            inputs.estimator, self.mode, inputs.task, seed=inputs.seed
        )

    def sample(self, inputs: diagnostics.Input) -> diagnostics.Input:
        """The input restricted to a seeded sample of evaluation rows.

        Args:
            inputs: The evaluation data.

        Returns:
            The input over at most `rows` rows (groups kept aligned).
        """
        total = len(inputs.features)
        if total <= self.rows:
            return inputs
        rng = numpy.random.default_rng(inputs.seed)
        kept = numpy.sort(rng.choice(total, self.rows, replace=False))
        groups = inputs.groups
        return dataclasses.replace(
            inputs,
            features=inputs.features.iloc[kept].reset_index(drop=True),
            target=inputs.target.iloc[kept].reset_index(drop=True),
            groups=None
            if groups is None
            else groups.iloc[kept].reset_index(drop=True),
        )

    def backdrop(self, inputs: diagnostics.Input) -> pandas.DataFrame:
        """The background rows absent features are drawn from.

        Args:
            inputs: The evaluation data, with development rows if any.

        Returns:
            At most `background` development rows (evaluation rows when
            there are none), seeded, with the evaluation columns.
        """
        pool = inputs.features if inputs.reference is None else inputs.reference
        pool = pool[list(inputs.features.columns)]
        if len(pool) <= self.background:
            return pool.reset_index(drop=True)
        rng = numpy.random.default_rng([inputs.seed, 1])
        kept = numpy.sort(rng.choice(len(pool), self.background, replace=False))
        return pool.iloc[kept].reset_index(drop=True)

    def run(
        self,
        inputs: diagnostics.Input,
        explainer: shapley.Explainer,
        estimator: Any | None = None,
    ) -> Run:
        """Explains the input's rows in chunks, inside the deadline.

        Args:
            inputs: The (sampled) evaluation data.
            explainer: The explainer.
            estimator: The model to explain; None for `inputs.estimator`.

        Returns:
            The attribution of the chunks explained before the deadline.
        """
        model = inputs.estimator if estimator is None else estimator
        background = self.backdrop(inputs)
        parts: list[shapley.Attribution] = []
        bounds = numpy.array_split(
            numpy.arange(len(inputs.features)), self.chunks
        )
        bounds = [chunk for chunk in bounds if len(chunk)]
        for chunk in bounds:
            if inputs.expired():
                break
            frame = inputs.features.iloc[chunk]
            parts.append(
                explainer.explain(model, frame, background, inputs.task)
            )
        done = len(parts)
        explained = sum(len(chunk) for chunk in bounds[:done])
        return Run(
            attribution=shapley.Attribution.join(parts) if parts else None,
            frame=inputs.features.iloc[:explained].reset_index(drop=True),
            done=done,
            planned=len(bounds),
        )


class Shapley(Explained):
    """H0: Shapley attributions with a bootstrap interval per feature.

    Catalogue H0 (ml_testing.md section 2.8) [135] [136]: TreeSHAP for
    trees, the permutation explainer otherwise; the global mean |phi| of
    each feature with a percentile bootstrap interval over the explained
    rows goes in the report. Every number, the per-feature ones and the
    total statistic, averages |phi| over the outputs, so a multiclass
    model's features add up to the total. H0 is a measurement, not a
    decision: it passes when every reported feature has an interval, and
    H1 (`Additivity`) and H7 (`Randomization`) decide whether the
    attributions can be trusted. The row's cost is cheap for trees and mid
    otherwise; the class is declared cheap and the permutation path is
    held inside the deadline by its chunks.

    Attributes:
        top: Features reported with an interval, 10 (the top-10 SHAP line
            of ml_testing.md section 3.1).
    """

    name = "shapley"
    ids = ("H0",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.CHEAP
    citations = ("[135]", "[136]")
    top: ClassVar[int] = 10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Explains the sampled rows and bootstraps each feature's mean |phi|.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Pass with the total mean |phi| as the statistic and the ranked
            features in `detail`; truncated when the deadline cut the
            explanation or a resample; unassessable when the explainer
            refuses the model, mode or task.
        """
        explainer = self.pick(inputs)
        reason = explainer.refusal(inputs.estimator, inputs.task)
        if reason:
            return self.refuse(reason)
        sampled = self.sample(inputs)
        found = self.run(sampled, explainer)
        about = {"explainer": explainer.name, "mode": explainer.mode.value}
        if found.attribution is None:
            return self.truncate(
                done=found.done, planned=found.planned, detail=about
            )
        attribution = found.attribution
        strength = attribution.strength() / attribution.phi.shape[2]
        explained = found.restrict(sampled)
        order = numpy.argsort(-attribution.magnitude(), kind="stable")
        ranked: list[dict[str, float | str | None]] = []
        cut = found.cut
        for index in order[: self.top]:
            interval = probe.Interval.resample(
                explained, lambda rows, k=index: strength[rows, k].mean()
            )
            ranked.append(
                {
                    "feature": attribution.features[index],
                    "magnitude": interval.estimate,
                    "low": interval.low,
                    "high": interval.high,
                }
            )
            if interval.truncated:
                cut = True
                break
        detail = {
            **about,
            "link": attribution.link.name,
            "rows": len(found.frame),
            "features": ranked,
        }
        total = float(attribution.magnitude().sum())
        if cut:
            return self.truncate(
                done=len(found.frame),
                planned=len(sampled.features),
                statistic=total,
                detail=detail,
            )
        if any(entry["low"] is None for entry in ranked):
            return self.refuse("too few scorable resamples", detail)
        return self.issue(verdict.Status.PASS, statistic=total, detail=detail)


class Additivity(Explained):
    """H1: the attributions add up to the model output in their link space.

    Catalogue H1 (ml_testing.md section 2.8) [135] [136]: the residual
    |f(x) - (phi0 + sum phi)| per row, f(x) computed from the estimator's
    own API through the attribution's declared link (`shapley.Link`), never
    from the explainer. A deterministic check: the largest residual is
    held to `additivity`, and the share of rows above it is reported with
    its Clopper-Pearson interval. A probability-versus-log-odds mismatch
    or a stale base value flags every row.

    Attributes:
        additivity: Ceiling on the largest residual, 1e-6. Derivation: the
            largest residual of interventional TreeSHAP on the planted
            forest, boosted and single-tree models was 2e-8 (shap compares
            float32 split thresholds) and of the permutation explainer
            1e-15; 1e-6 is 50 times the former and far below a stale base
            value or a link mismatch (0.01 and above).
    """

    name = "additivity"
    ids = ("H1",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.CHEAP
    citations = ("[135]", "[136]")
    additivity: ClassVar[float] = 1e-6

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Explains the sampled rows and measures each row's residual.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the largest residual exceeds `additivity`; truncated
            (with the partial residual) when the deadline cut the
            explanation; unassessable when the explainer refuses.
        """
        explainer = self.pick(inputs)
        reason = explainer.refusal(inputs.estimator, inputs.task)
        if reason:
            return self.refuse(reason)
        found = self.run(self.sample(inputs), explainer)
        threshold = verdict.Ceiling(name="additivity", value=self.additivity)
        if found.attribution is None:
            return self.truncate(
                done=0, planned=found.planned, threshold=threshold
            )
        residual = found.attribution.residual(inputs.estimator, found.frame)
        worst = float(residual.max())
        flagged = int(numpy.sum(residual > self.additivity))
        share = probe.Interval.exact(flagged, len(residual))
        detail = {
            "explainer": explainer.name,
            "link": found.attribution.link.name,
            "rows": len(residual),
            "flagged": flagged,
            "share": share.estimate,
            "low": share.low,
            "high": share.high,
        }
        if found.cut:
            return self.truncate(
                done=found.done,
                planned=found.planned,
                statistic=worst,
                low=worst,
                high=worst,
                threshold=threshold,
                detail=detail,
            )
        interval = probe.Interval(estimate=worst, low=worst, high=worst)
        return self.decide(interval, threshold, detail)


class Scrambler(abc.ABC):
    """Builds a randomized twin of a fitted model, for H7.

    A subclass that declares `name` registers itself; `find` tries them in
    `rank` order.

    Attributes:
        name: The stored name of the scrambler.
        rank: Order in which `find` tries it, lowest first.
        registry: Every concrete subclass.
    """

    name: ClassVar[str]
    rank: ClassVar[int]
    registry: ClassVar[list[type["Scrambler"]]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Scrambler.registry.append(cls)

    @classmethod
    def find(
        cls, estimator: Any, inputs: diagnostics.Input
    ) -> "Scrambler | None":
        """The first scrambler, by rank, that accepts a model.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data (development rows for a refit).

        Returns:
            An instance, None when none accepts the model.
        """
        ranked = sorted(Scrambler.registry, key=lambda kind: kind.rank)
        for kind in ranked:
            if kind.accepts(estimator, inputs):
                return kind()
        return None

    @classmethod
    @abc.abstractmethod
    def accepts(cls, estimator: Any, inputs: diagnostics.Input) -> bool:
        """Whether the scrambler can randomize a model.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data.

        Returns:
            True when it can.
        """

    @abc.abstractmethod
    def twin(
        self,
        estimator: Any,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,
    ) -> Any:
        """A randomized twin of the model; the model itself is unchanged.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data.
            rng: The source of randomness.

        Returns:
            The twin.
        """


class Leaves(Scrambler):
    """Shuffles the leaf values of every tree among its leaves.

    Attributes:
        name: "leaves".
    """

    name = "leaves"
    rank = 0

    @classmethod
    def accepts(cls, estimator: Any, inputs: diagnostics.Input) -> bool:  # noqa: ARG003 -- Scrambler.accepts
        """Whether the model is a scikit-learn tree or tree ensemble.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data.

        Returns:
            True when it has trees.
        """
        return bool(cls.trees(estimator))

    @staticmethod
    def trees(estimator: Any) -> list[Any]:
        """The scikit-learn trees of a model.

        Args:
            estimator: The fitted model.

        Returns:
            The model itself when it is a tree, its members when every one
            is, else an empty list.
        """
        if hasattr(estimator, "tree_"):
            return [estimator]
        members = numpy.ravel(
            numpy.asarray(getattr(estimator, "estimators_", []), dtype=object)
        )
        if members.size and all(hasattr(item, "tree_") for item in members):
            return list(members)
        return []

    def twin(
        self,
        estimator: Any,
        inputs: diagnostics.Input,  # noqa: ARG002 -- Scrambler.twin
        rng: numpy.random.Generator,
    ) -> Any:
        """A copy whose leaves hold each other's values.

        Args:
            estimator: The fitted tree model.
            inputs: The evaluation data.
            rng: The source of the permutations.

        Returns:
            The copy, with the same splits and shuffled leaf values.
        """
        twin = copy.deepcopy(estimator)
        for item in self.trees(twin):
            values = item.tree_.value
            leaves = item.tree_.children_left == -1
            values[leaves] = values[leaves][rng.permutation(leaves.sum())]
        return twin


class Relabel(Scrambler):
    """Refits a fresh copy on permuted labels (the noise-retrained twin).

    Attributes:
        name: "relabel".
    """

    name = "relabel"
    rank = 1

    @classmethod
    def accepts(cls, estimator: Any, inputs: diagnostics.Input) -> bool:
        """Whether the model can be cloned and there are labels to refit on.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data, with development rows.

        Returns:
            True when a refit is possible.
        """
        return (
            hasattr(estimator, "get_params")
            and inputs.reference is not None
            and inputs.labels is not None
        )

    def twin(
        self,
        estimator: Any,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,
    ) -> Any:
        """A clone fitted on the development rows with shuffled labels.

        Args:
            estimator: The fitted model.
            inputs: The evaluation data, with development rows and labels.
            rng: The source of the permutation.

        Returns:
            The fitted clone.
        """
        reference, labels = inputs.development()
        shuffled = pandas.Series(
            rng.permutation(labels.to_numpy()), name=labels.name
        )
        fresh = cast("models.Estimator", base.clone(estimator))
        return fresh.fit(reference[list(inputs.features.columns)], shuffled)


class Randomization(Explained):
    """H7: model randomization sanity check (Adebayo et al.).

    Catalogue H7 (ml_testing.md section 2.8) [26]. `twins` randomized twins
    of the model are built (`Scrambler`: shuffled leaf values for trees,
    else the row's noise-retrained twin, refit on permuted labels) and the
    same rows explained for each. The similarity of two explanations is
    the Spearman correlation of their flattened signed attributions. The
    test fails when the median similarity of the original to its twins
    reaches the `quantile` of the similarities between pairs of twins: an
    explanation as much like a randomized model's as unrelated models'
    explanations are like each other carries no evidence that it depends
    on the model. A model-independent explainer gives similarity 1
    everywhere and fails.

    Attributes:
        twins: Randomized twins, 6. Derivation: their 15 pairs are the
            fewest that put a 0.95 quantile inside the null sample
            (interpolated between the two largest of 15) at a cost of
            seven explanations.
        quantile: The null quantile the median similarity is held to,
            0.95 (the row's rule; one minus `alpha` of section 0).
        tie: Subtracted from the null quantile, 1e-9, so a median exactly
            at the quantile fails; Spearman values on more than a few rows
            differ by far more than this.
        rows: Rows explained, 100. Derivation: seven explanations of 100
            rows cost 3.5 of H0's 200-row explanations, and each Spearman
            then pairs at least 200 values (two features).
    """

    name = "scrambling"
    ids = ("H7",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.CHEAP
    citations = ("[26]",)
    twins: ClassVar[int] = 6
    quantile: ClassVar[float] = 0.95
    tie: ClassVar[float] = 1e-9
    rows = 100

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Explains the model and its twins and compares the explanations.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the median similarity reaches the null quantile;
            truncated when the deadline cut an explanation; unassessable
            when the explainer refuses or no twin can be built.

        Raises:
            ScmleError: If an uncut explanation holds no attribution.
        """
        explainer = self.pick(inputs)
        scrambler = Scrambler.find(inputs.estimator, inputs)
        reason = explainer.refusal(inputs.estimator, inputs.task)
        if not reason and scrambler is None:
            reason = (
                "no parameter randomization or refit is defined for "
                f"{type(inputs.estimator).__name__}"
            )
        if reason or scrambler is None:
            return self.refuse(reason)
        sampled = self.sample(inputs)
        planned = self.twins + 1
        flats: list[numpy.ndarray] = []
        rng = numpy.random.default_rng([inputs.seed, 2])
        model = inputs.estimator
        for done in range(planned):
            if done:
                model = scrambler.twin(inputs.estimator, inputs, rng)
            found = self.run(sampled, explainer, model)
            if found.cut:
                return self.truncate(done=done, planned=planned)
            if found.attribution is None:
                logger.error("an uncut explanation holds no attribution")
                raise errors.ScmleError("no evaluation row was explained")
            flats.append(found.attribution.phi.ravel())
        similar = [self.similarity(flats[0], item) for item in flats[1:]]
        null = [
            self.similarity(left, right)
            for left, right in itertools.combinations(flats[1:], 2)
        ]
        statistic = float(numpy.median(similar))
        bar = float(numpy.quantile(null, self.quantile))
        detail = {
            "explainer": explainer.name,
            "scrambler": scrambler.name,
            "twins": self.twins,
            "null": bar,
        }
        threshold = verdict.Ceiling(name="randomization", value=bar - self.tie)
        interval = probe.Interval(
            estimate=statistic, low=statistic, high=statistic
        )
        return self.decide(interval, threshold, detail)

    @staticmethod
    def similarity(left: numpy.ndarray, right: numpy.ndarray) -> float:
        """Spearman correlation of two flattened attributions.

        Args:
            left: One attribution, flattened.
            right: Another, of the same rows and shape.

        Returns:
            The correlation; 1.0 when both are constant and equal, 0.0
            when either is constant otherwise (no rank association).
        """
        if numpy.ptp(left) == 0.0 or numpy.ptp(right) == 0.0:
            return 1.0 if numpy.array_equal(left, right) else 0.0
        return float(stats.spearmanr(left, right).statistic)


class Agreement(Explained):
    """H15: the SHAP ranking agrees with held-out permutation importance.

    Catalogue H15 (ml_testing.md section 2.8) [153]: two explainers that
    rank the features differently cannot both be reported as "the"
    importance. The Spearman correlation between the global mean |phi| and
    the metric drop of `importance.Importance` over the features both
    measured is held to `agreement`. A deterministic statistic: the
    permutation importance has no row-level decomposition to resample.

    Attributes:
        agreement: Floor on the rank correlation, 0.5. Derivation: below
            it the two rankings share under a quarter of their rank
            variance (rho^2 < 0.25), Cohen's boundary of a large
            association, so presenting either ranking alone misstates
            the evidence.
        fewest: Features below which a rank correlation is refused, 3: two
            features give only +/- 1.
    """

    name = "agreement"
    ids = ("H15",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.CHEAP
    citations = ("[153]",)
    agreement: ClassVar[float] = 0.5
    fewest: ClassVar[int] = 3

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares the SHAP ranking with permutation importance.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the rank correlation is below `agreement`; truncated
            when the deadline cut either measurement; unassessable when
            the explainer refuses, there are too few features or the
            permutation importance is undefined.
        """
        explainer = self.pick(inputs)
        reason = explainer.refusal(inputs.estimator, inputs.task)
        if inputs.features.shape[1] < self.fewest:
            reason = reason or f"fewer than {self.fewest} features to rank"
        if reason:
            return self.refuse(reason)
        threshold = verdict.Floor(name="agreement", value=self.agreement)
        found = self.run(self.sample(inputs), explainer)
        if found.attribution is None or found.cut:
            return self.truncate(
                done=found.done, planned=found.planned, threshold=threshold
            )
        permuted = importance.Importance().compute(inputs)
        if permuted.get("available") is False:
            return self.refuse(str(permuted["reason"]))
        if permuted["truncated"]:
            return self.truncate(
                done=permuted["features_measured"],
                planned=permuted["features_total"],
                threshold=threshold,
            )
        drops = {
            item["feature"]: item["importance"] for item in permuted["features"]
        }
        attribution = found.attribution
        shared = [name for name in attribution.features if name in drops]
        if len(shared) < self.fewest:
            return self.refuse(
                f"fewer than {self.fewest} features in both rankings"
            )
        magnitude = dict(
            zip(attribution.features, attribution.magnitude(), strict=True)
        )
        left = numpy.array([magnitude[name] for name in shared])
        right = numpy.array([drops[name] for name in shared])
        rho = Randomization.similarity(left, right)
        detail = {
            "explainer": explainer.name,
            "metric": permuted["metric"],
            "features": len(shared),
            "shap": [shared[k] for k in numpy.argsort(-left, kind="stable")][
                :10
            ],
            "permutation": [
                shared[k] for k in numpy.argsort(-right, kind="stable")
            ][:10],
        }
        interval = probe.Interval(estimate=rho, low=rho, high=rho)
        return self.decide(interval, threshold, detail)
