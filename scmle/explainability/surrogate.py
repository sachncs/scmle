"""Surrogate explanations and the base every explanation probe shares.

`Examiner` is the intermediate base of the explanation probes of
plan/research/ml_testing.md section 2.8: it reads the numeric columns, the
comparable model output of a task (`response.Response`), seeded row samples,
an occlusion attribution and a refit of the candidate on new labels.

`Lime` is the in-house LIME of Ribeiro et al.: Gaussian perturbations around
a row, an exponential kernel on the standardised distance and a weighted
ridge fit, whose coefficients are the local attribution and whose weighted
R squared is its local fidelity. The `lime` package has no wheel on the
supported Python (ml_testing.md section 4.1), so it is written here.

Two probes use them: `Fidelity` (H21) scores a global surrogate tree on
held-out rows, and `Faithful` (H28) compares LIME's local fidelity between
protected groups.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import functools
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy
import pandas
from sklearn import base
from sklearn import linear_model
from sklearn import tree

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import local
from scmle.explainability import response

if TYPE_CHECKING:
    from scmle.contracts import models

logger = logging.getLogger(__name__)

# The tasks whose model output is one comparable number per row.
TABULAR = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
# LIME's default kernel width per square root of the column count
# (Ribeiro et al., lime_tabular: 0.75 * sqrt(d)).
KERNEL = 0.75
# Ridge penalty of the local fit, LIME's default (Ridge(alpha=1)).
PENALTY = 1.0
# Fewest rows a variance, or groups a gap, is defined over.
PAIR = 2


class Examiner(probe.Probe):
    """Base of the explanation probes: columns, outputs, samples, refits.

    It declares no catalogue ids, so it is not registered.

    Attributes:
        count: Evaluation rows a probe explains, at most.
        width: Background rows an attribution averages over, at most.
    """

    axis = verdict.Axis.EXPLAINABILITY
    tasks = TABULAR
    count: ClassVar[int] = 40
    width: ClassVar[int] = local.MAX_BACKGROUND

    def columns(self, inputs: diagnostics.Input) -> list[str]:
        """The numeric columns an attribution moves.

        Args:
            inputs: The evaluation data and its plan.

        Returns:
            The plan's numeric columns present in the features.
        """
        present = set(inputs.features.columns)
        return [column for column in inputs.plan.numeric if column in present]

    def score(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """The comparable model output of each row.

        Args:
            inputs: The diagnostic input holding the estimator.
            frame: Rows to score.

        Returns:
            The task's score (`response.Response`) as floats.
        """
        output = response.Response.registry[inputs.task]
        return numpy.asarray(output.score(inputs, frame), dtype=float)

    def positions(self, inputs: diagnostics.Input, count: int) -> numpy.ndarray:
        """A seeded sample of evaluation row positions, sorted.

        Args:
            inputs: The evaluation data and seed.
            count: Rows wanted.

        Returns:
            At most `count` distinct positions.
        """
        rows = len(inputs.features)
        rng = numpy.random.default_rng(inputs.seed)
        return numpy.sort(rng.choice(rows, min(count, rows), replace=False))

    def narrow(
        self, inputs: diagnostics.Input, positions: numpy.ndarray
    ) -> diagnostics.Input:
        """The input restricted to some evaluation rows.

        A bootstrap over explained rows (`probe.Interval.resample`) then
        resamples only them, keeping their entity groups.

        Args:
            inputs: The evaluation data.
            positions: Positions of the rows kept.

        Returns:
            The input with those features, targets and groups.
        """
        groups = inputs.groups
        return dataclasses.replace(
            inputs,
            features=inputs.features.iloc[positions].reset_index(drop=True),
            target=inputs.target.iloc[positions].reset_index(drop=True),
            groups=None
            if groups is None
            else groups.iloc[positions].reset_index(drop=True),
        )

    def background(self, inputs: diagnostics.Input) -> pandas.DataFrame:
        """A seeded sample of development rows standing for typical input.

        Args:
            inputs: The development rows (`reference`), or the evaluation
                rows when there are none.

        Returns:
            At most `width` rows, indexed from zero.
        """
        pool = inputs.features if inputs.reference is None else inputs.reference
        rng = numpy.random.default_rng(inputs.seed + 1)
        size = min(self.width, len(pool))
        picked = numpy.sort(rng.choice(len(pool), size, replace=False))
        return pool.iloc[picked].reset_index(drop=True)

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """The occlusion attribution of each row over the numeric columns.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows to explain.
            background: Rows a column is replaced by, in turn.

        Returns:
            One row per explained row, one column per numeric column
            (`local.Occlusion`).
        """
        columns = self.columns(inputs)
        occlusion = local.Occlusion(
            functools.partial(self.score, inputs), columns
        )
        table = occlusion.explain(rows.reset_index(drop=True), background)
        return table[columns].to_numpy(dtype=float)

    @staticmethod
    def average(
        values: numpy.ndarray, positions: numpy.ndarray
    ) -> float | None:
        """The mean of the defined per-row values at some positions.

        Args:
            values: One value per explained row, NaN where undefined.
            positions: Resampled positions.

        Returns:
            The mean, None when no value at the positions is defined.
        """
        drawn = values[positions]
        drawn = drawn[numpy.isfinite(drawn)]
        return float(drawn.mean()) if len(drawn) else None

    def refit(
        self,
        inputs: diagnostics.Input,
        features: pandas.DataFrame,
        labels: pandas.Series,
    ) -> Any | None:
        """A fresh copy of the candidate fitted on other rows or labels.

        Args:
            inputs: The diagnostic input holding the estimator.
            features: Rows to fit on.
            labels: Their target.

        Returns:
            The fitted copy, or None when the estimator cannot be cloned
            (a wrapper that is not a scikit-learn estimator).
        """
        try:
            fresh = cast("models.Estimator", base.clone(inputs.estimator))
        except TypeError:
            logger.debug("refused: estimator cannot be cloned for a refit")
            return None
        return fresh.fit(features, labels)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Local:
    """One LIME explanation.

    Attributes:
        coefficients: The weighted ridge slope per column, per standard
            deviation of the column.
        fidelity: The weighted R squared of the local fit, 0 when it is
            undefined.
    """

    coefficients: numpy.ndarray
    fidelity: float


class Lime:
    """In-house LIME: a kernel-weighted ridge fit around one row.

    Attributes:
        score: Maps rows to one model output each.
        columns: The columns perturbed; the others keep the row's values.
        samples: Perturbations per explained row.
        seed: Seed of the perturbations; None draws fresh unseeded
            perturbations each time.
        shared: Whether every row takes the same draws from `seed` (so
            neighbouring rows differ only by the model); False draws each
            row's from the seed and the row's position.
        spread: Standard deviation of each column in the background.
        kernel: Kernel width on the standardised distance.
    """

    def __init__(
        self,
        score: Callable[[pandas.DataFrame], numpy.ndarray],
        background: pandas.DataFrame,
        columns: Sequence[str],
        *,
        samples: int,
        seed: int | None,
        shared: bool = True,
    ) -> None:
        """Binds the explainer to a model output and a background.

        Args:
            score: Maps rows to one model output each.
            background: Typical rows; their spread scales the noise.
            columns: The columns perturbed.
            samples: Perturbations per explained row.
            seed: Seed of the perturbations, None for unseeded.
            shared: Whether every row takes the same draws.
        """
        self.score = score
        self.columns = list(columns)
        self.samples = samples
        self.seed = seed
        self.shared = shared
        spread = background[self.columns].std().to_numpy(dtype=float)
        self.spread = numpy.where(spread > 0, spread, 1.0)
        self.kernel = KERNEL * math.sqrt(len(self.columns))

    def perturb(
        self, rows: pandas.DataFrame, position: int
    ) -> tuple[pandas.DataFrame, numpy.ndarray]:
        """Gaussian perturbations of one row.

        Args:
            rows: The rows explained, indexed from zero.
            position: The row perturbed.

        Returns:
            The perturbed rows and their standardised offsets.
        """
        entropy = self.seed
        if self.seed is not None and not self.shared:
            entropy = [self.seed, position]
        rng = numpy.random.default_rng(entropy)
        offsets = rng.normal(size=(self.samples, len(self.columns)))
        frame = rows.iloc[[position] * self.samples].reset_index(drop=True)
        frame[self.columns] = (
            frame[self.columns].to_numpy(dtype=float) + offsets * self.spread
        )
        return frame, offsets

    def local(self, rows: pandas.DataFrame, position: int) -> Local:
        """Explains one row.

        Args:
            rows: The rows explained, indexed from zero.
            position: The row explained.

        Returns:
            The local slopes and the local fit's weighted R squared.
        """
        frame, offsets = self.perturb(rows, position)
        outputs = self.score(frame)
        distance = numpy.sqrt((offsets**2).sum(axis=1))
        weights = numpy.exp(-(distance**2) / self.kernel**2)
        fit = linear_model.Ridge(alpha=PENALTY)
        fit.fit(offsets, outputs, sample_weight=weights)
        fidelity = probe.Interval.finite(
            fit.score(offsets, outputs, sample_weight=weights)
            if numpy.ptp(outputs) > 0
            else None
        )
        return Local(
            coefficients=numpy.asarray(fit.coef_, dtype=float),
            fidelity=0.0 if fidelity is None else fidelity,
        )

    def explain(self, rows: pandas.DataFrame) -> numpy.ndarray:
        """Explains every row.

        Args:
            rows: The rows explained.

        Returns:
            The local slopes, one row per explained row.
        """
        table = rows.reset_index(drop=True)
        return numpy.vstack(
            [self.local(table, k).coefficients for k in range(len(table))]
        )


class Fidelity(Examiner):
    """H21: a global surrogate tree's fidelity on held-out rows.

    A depth-limited regression tree is fitted to the model's output on one
    half of the evaluation rows and scored (R squared against the model's
    output) on the other half; the in-sample R squared is reported beside
    it, so an in-sample leak shows as a gap. ml_testing.md section 2.8 row
    H21, reference [162].

    Attributes:
        depth: Depth of the surrogate tree, 3: at most eight leaves, the
            largest rule set a reader can follow (a published surrogate
            must stay readable to be worth publishing).
        fidelity: Floor on the held-out R squared, 0.80. Derivation: a
            surrogate that leaves more than a fifth of the model's output
            variance unexplained misdescribes the model on a material share
            of rows; kept a variable until the planted-defect study (wave
            R3) sets its operating characteristic.
    """

    name = "surrogate"
    ids = ("H21",)
    cost = verdict.Cost.CHEAP
    citations = ("[162]",)
    depth: ClassVar[int] = 3
    fidelity: ClassVar[float] = 0.80

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Fits the surrogate on one half and scores it on the other.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The held-out R squared against `fidelity`, with the
            in-sample R squared and the worst protected group in detail.
        """
        columns = self.columns(inputs)
        if not columns:
            return self.refuse("no numeric column to fit a surrogate on")
        matrix = inputs.features[columns].to_numpy(dtype=float)
        outputs = self.score(inputs, inputs.features)
        rng = numpy.random.default_rng(inputs.seed)
        held = rng.permutation(len(outputs)) % 2 == 1
        surrogate = tree.DecisionTreeRegressor(
            max_depth=self.depth, random_state=inputs.seed
        ).fit(matrix[~held], outputs[~held])
        fitted = surrogate.predict(matrix)
        statistic = functools.partial(self.agreement, outputs, fitted, held)
        interval = probe.Interval.resample(inputs, statistic)
        detail: dict[str, float | int | None] = {
            "insample": self.agreement(
                outputs, fitted, ~held, numpy.arange(len(outputs))
            ),
            "depth": self.depth,
        }
        if inputs.sensitive and inputs.sensitive[0] in inputs.features:
            levels = inputs.features[inputs.sensitive[0]].to_numpy()
            scores = [
                self.agreement(
                    outputs,
                    fitted,
                    held & (levels == level),
                    numpy.arange(len(levels)),
                )
                for level in numpy.unique(levels)
            ]
            known = [value for value in scores if value is not None]
            detail["worst"] = min(known) if known else None
        return self.decide(
            interval,
            verdict.Floor(name="fidelity", value=self.fidelity),
            detail,
        )

    @staticmethod
    def agreement(
        outputs: numpy.ndarray,
        fitted: numpy.ndarray,
        kept: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """R squared of the surrogate against the model on some rows.

        Args:
            outputs: The model's output of every row.
            fitted: The surrogate's output of every row.
            kept: Which rows count (the held-out half).
            positions: Resampled row positions.

        Returns:
            One minus the residual over the total sum of squares on the
            kept positions, None when they are too few or constant.
        """
        chosen = positions[kept[positions]]
        if len(chosen) < PAIR:
            return None
        truth = outputs[chosen]
        total = float(((truth - truth.mean()) ** 2).sum())
        if total <= 0:
            return None
        return 1.0 - float(((truth - fitted[chosen]) ** 2).sum()) / total


class Faithful(Examiner):
    """H28: the gap in LIME's local fidelity between protected groups.

    LIME (`Lime`, perturbing the numeric columns other than the sensitive
    one) explains a sample of evaluation rows; the statistic is the largest
    difference in mean local fidelity between the groups of the first
    sensitive column, with a bootstrap interval over the explained rows.
    ml_testing.md section 2.8 row H28, reference [140].

    Attributes:
        gap: Ceiling on the fidelity gap, 0.10. Derivation: the fairness
            parity bar of section 3.2 (0.10) applied to explanation
            quality, so a group whose explanations fit ten points of R
            squared worse is flagged; kept a variable.
        samples: Perturbations per explained row, 200: a ridge on d
            columns with 200 kernel-weighted points has a slope standard
            error about 1/sqrt(200) of the residual spread.
        minimum: Fewest explained rows a group needs, 10, below which the
            group is under the power rule and the test is unassessable.
    """

    name = "faithfulness"
    ids = ("H28",)
    cost = verdict.Cost.OPTIN
    citations = ("[140]",)
    count = 80
    gap: ClassVar[float] = 0.10
    samples: ClassVar[int] = 200
    minimum: ClassVar[int] = 10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Explains each sampled row and compares fidelity by group.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The fidelity gap against `gap`; unassessable without a
            sensitive column or with a group under `minimum` rows.
        """
        if not inputs.sensitive or inputs.sensitive[0] not in inputs.features:
            return self.refuse("no sensitive column is declared")
        sensitive = inputs.sensitive[0]
        columns = [c for c in self.columns(inputs) if c not in inputs.sensitive]
        if not columns:
            return self.refuse("no numeric column besides the sensitive one")
        chosen = self.positions(inputs, self.count)
        narrow = self.narrow(inputs, chosen)
        levels = narrow.features[sensitive].to_numpy()
        names, counts = numpy.unique(levels, return_counts=True)
        if len(names) < PAIR or counts.min() < self.minimum:
            return self.refuse(
                f"a group has fewer than {self.minimum} explained rows",
                {"smallest": int(counts.min()), "groups": len(names)},
            )
        lime = Lime(
            functools.partial(self.score, inputs),
            self.background(inputs),
            columns,
            samples=self.samples,
            seed=inputs.seed,
        )
        fidelity = numpy.zeros(len(chosen))
        for position in range(len(chosen)):
            cut = self.cutoff(inputs, done=position, planned=len(chosen))
            if cut is not None:
                return cut
            fidelity[position] = lime.local(narrow.features, position).fidelity
        statistic = functools.partial(self.spread, fidelity, levels)
        interval = probe.Interval.resample(narrow, statistic)
        return self.decide(
            interval,
            verdict.Ceiling(name="gap", value=self.gap),
            {"rows": len(chosen), "mean": float(fidelity.mean())},
        )

    def spread(
        self,
        fidelity: numpy.ndarray,
        levels: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """The largest gap in mean fidelity between groups.

        Args:
            fidelity: Local fidelity of each explained row.
            levels: The sensitive group of each explained row.
            positions: Resampled positions of explained rows.

        Returns:
            The largest minus the smallest group mean, None when a
            resample holds fewer than two groups.
        """
        drawn = levels[positions]
        means = [
            float(fidelity[positions][drawn == level].mean())
            for level in numpy.unique(drawn)
        ]
        return max(means) - min(means) if len(means) > 1 else None
