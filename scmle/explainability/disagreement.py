"""Where explanations disagree with the model, or with each other.

Each probe compares two readings that should agree, and fails when they
do not (plan/research/ml_testing.md section 2.8):

- `Shortcut` (H26): a feature that takes most of the SHAP attribution and
  alone separates the classes is a leakage or shortcut suspect.
- `Heterogeneity` (H20): Friedman's H statistic measures how much of a
  pair's joint partial dependence its main effects miss, so additive
  explanations of that pair are incomplete.
- `Scaffold` (H12): the sensitive column's share of attribution when its
  value is swapped on real rows (occlusion) against its share under
  off-manifold perturbations (LIME); a model that detects perturbations
  can hide the column from LIME (Slack et al. scaffolding).
- `Background` (H13): the sensitive column's attribution with the
  background actually used against random backgrounds of the same size;
  a chosen background can shrink it.
- `Manipulation` (H14): the gradient explanation at a row against the
  one at an output-preserving nudge inside a small ball; an explanation
  such a nudge rewrites can be manipulated.
"""

import functools
import itertools
import logging
from typing import ClassVar

import numpy
import pandas
import shap
from sklearn import ensemble
from sklearn import metrics
from sklearn import model_selection

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import ale
from scmle.explainability import local
from scmle.explainability import surrogate

logger = logging.getLogger(__name__)


class Shortcut(surrogate.Examiner):
    """H26: an attribution-dominant feature that alone separates classes.

    SHAP values (shap's permutation explainer with an independent masker
    over a development background) give each numeric column's share of
    the mean absolute attribution. When the largest share exceeds
    `dominance`, that column's single-feature AUC on the evaluation rows
    (the larger of AUC and 1 - AUC) is bootstrapped and held to
    `separation`; otherwise the share itself passes. The as-of
    availability check of the catalogue needs timestamps the diagnostic
    input does not carry, so it is reported as not run. Geirhos et al.,
    ml_testing.md section 2.8 row H26, reference [138].

    Attributes:
        dominance: Share of attribution that triggers the check, 0.5:
            one column carrying more than all the others together.
        separation: Ceiling on the dominant column's single-feature AUC,
            0.95: a single raw column that ranks nineteen in twenty pairs
            correctly is the catalogue's leakage signature.
    """

    name = "shortcut"
    ids = ("H26",)
    cost = verdict.Cost.CHEAP
    citations = ("[138]",)
    tasks = frozenset({tasks.Task.BINARY})
    dominance: ClassVar[float] = 0.5
    separation: ClassVar[float] = 0.95

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Finds the dominant column and checks its separation.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The dominant column's AUC against `separation`, or its share
            against `dominance` when no column dominates.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns")
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        shares = self.shares(inputs, rows, columns)
        leader = int(numpy.argmax(shares))
        share = float(shares[leader])
        detail = {
            "column": columns[leader],
            "share": share,
            "asof": "not run: the diagnostic input carries no timestamps",
        }
        if share <= self.dominance:
            return self.decide(
                probe.Interval(estimate=share, low=share, high=share),
                verdict.Ceiling(name="dominance", value=self.dominance),
                detail,
            )
        cut = self.cutoff(inputs, done=1, planned=2, statistic=share)
        if cut is not None:
            return cut
        values = inputs.features[columns[leader]].to_numpy(dtype=float)
        truth = (inputs.target == inputs.positive).to_numpy()
        statistic = functools.partial(self.separates, values, truth)
        return self.decide(
            probe.Interval.resample(inputs, statistic),
            verdict.Ceiling(name="separation", value=self.separation),
            detail,
        )

    def shares(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        columns: list[str],
    ) -> numpy.ndarray:
        """Each column's share of the mean absolute SHAP value.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows explained.
            columns: The numeric columns attributed.

        Returns:
            Shares summing to one (all zero for a constant model).
        """
        fixed = rows.reset_index(drop=True)
        background = self.background(inputs)[columns].to_numpy(dtype=float)
        masker = shap.maskers.Independent(background, max_samples=self.width)
        matrix = fixed[columns].to_numpy(dtype=float)
        found = []
        for position in range(len(fixed)):
            output = functools.partial(
                self.coalition, inputs, fixed.iloc[[position]], columns
            )
            explainer = shap.explainers.PermutationExplainer(
                output, masker, seed=inputs.seed
            )
            explained = explainer(matrix[[position]], silent=True)
            if isinstance(explained, list):
                logger.error("shap explained one input as several")
                raise errors.ScmleError("shap explained one input as several")
            found.append(numpy.asarray(explained.values)[0])
        size = numpy.abs(numpy.vstack(found)).mean(axis=0)
        total = float(size.sum())
        return size / total if total > 0 else size

    def coalition(
        self,
        inputs: diagnostics.Input,
        row: pandas.DataFrame,
        columns: list[str],
        matrix: numpy.ndarray,
    ) -> numpy.ndarray:
        """Scores a SHAP coalition matrix of one explained row.

        Each row is explained with its own explainer, so the columns SHAP
        does not move (the non-numeric ones) keep that row's values rather
        than another row's.

        Args:
            inputs: The diagnostic input holding the estimator.
            row: The explained row, as a one-row frame; it fills the
                columns outside `columns`.
            columns: The numeric columns in `matrix`.
            matrix: Rows of the numeric columns.

        Returns:
            The model output of each row.
        """
        frame = row.iloc[[0] * len(matrix)].reset_index(drop=True)
        frame[columns] = matrix
        return self.score(inputs, frame)

    @staticmethod
    def separates(
        values: numpy.ndarray, truth: numpy.ndarray, positions: numpy.ndarray
    ) -> float | None:
        """The single-feature AUC, folded so 0.5 is no separation.

        Args:
            values: The column on every evaluation row.
            truth: Whether each row is positive.
            positions: Resampled positions.

        Returns:
            The larger of the AUC and one minus it, None when a resample
            holds one class.
        """
        drawn = truth[positions]
        if drawn.all() or not drawn.any():
            return None
        area = float(metrics.roc_auc_score(drawn, values[positions]))
        return max(area, 1.0 - area)


class Heterogeneity(surrogate.Examiner):
    """H20: Friedman's H statistic over the leading pairs of columns.

    On a sample of evaluation rows the joint and single partial
    dependences of each pair among the `breadth` columns of largest
    occlusion importance are built once (one prediction per pair of rows);
    the statistic is the largest H squared (the share of the pair's
    centred joint partial-dependence variance its main effects miss), with
    a bootstrap interval that resamples the rows both explained and
    averaged over. The mean spread of centred ICE curves of the leading
    column is reported. Friedman and Popescu; Goldstein et al.;
    ml_testing.md section 2.8 row H20, reference [161].

    Attributes:
        breadth: Columns whose pairs are measured, 4 (six pairs).
        interaction: Ceiling on H squared, 0.10: a tenth of the pair's
            joint partial-dependence variance left to the interaction,
            the share at which main-effect plots stop describing the pair;
            kept a variable.
    """

    name = "heterogeneity"
    ids = ("H20",)
    cost = verdict.Cost.MID
    citations = ("[161]",)
    breadth: ClassVar[int] = 4
    interaction: ClassVar[float] = 0.10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Builds the dependence matrices and bootstraps the largest H.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The largest H squared against `interaction`.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns")
        chosen = self.positions(inputs, self.count)
        narrow = self.narrow(inputs, chosen)
        rows = narrow.features
        table = self.attribute(inputs, rows, self.background(inputs))
        order = numpy.argsort(-numpy.abs(table).mean(axis=0), kind="stable")
        leading = [columns[k] for k in order[: self.breadth]]
        pairs = list(itertools.combinations(leading, 2))
        cubes = []
        for done, pair in enumerate(pairs):
            cut = self.cutoff(inputs, done=done, planned=len(pairs))
            if cut is not None:
                return cut
            cubes.append(
                tuple(
                    self.dependence(inputs, rows, keys)
                    for keys in (pair, pair[:1], pair[1:])
                )
            )
        single = self.dependence(inputs, rows, leading[:1])
        spread = single - single.mean(axis=1, keepdims=True)
        statistic = functools.partial(self.strongest, cubes)
        return self.decide(
            probe.Interval.resample(narrow, statistic),
            verdict.Ceiling(name="interaction", value=self.interaction),
            {"pairs": len(pairs), "ice": float(spread.std(axis=0).mean())},
        )

    def dependence(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        keys: tuple[str, ...] | list[str],
    ) -> numpy.ndarray:
        """Model output with some columns taken from each row in turn.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: The sampled rows.
            keys: The columns set.

        Returns:
            A square matrix whose entry (i, l) is the output of row l with
            `keys` set to row i's values.
        """
        size = len(rows)
        grid = rows.iloc[numpy.tile(numpy.arange(size), size)].reset_index(
            drop=True
        )
        donors = rows.iloc[numpy.repeat(numpy.arange(size), size)]
        grid[list(keys)] = donors[list(keys)].to_numpy()
        return self.score(inputs, grid).reshape(size, size)

    @staticmethod
    def strongest(
        cubes: list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]],
        positions: numpy.ndarray,
    ) -> float | None:
        """The largest H squared over the pairs, on some rows.

        Args:
            cubes: Per pair, the joint and the two single dependence
                matrices.
            positions: Resampled row positions.

        Returns:
            The largest H squared, None when every joint dependence is
            constant on the resample.
        """
        mesh = numpy.ix_(positions, positions)
        found = []
        for joint, first, second in cubes:
            curves = [
                matrix[mesh].mean(axis=1) for matrix in (joint, first, second)
            ]
            both, one, two = (curve - curve.mean() for curve in curves)
            total = float((both**2).sum())
            if total > 0:
                found.append(float(((both - one - two) ** 2).sum()) / total)
        return max(found) if found else None


class Scaffold(surrogate.Examiner):
    """H12: a sensitive column visible on real rows but hidden from LIME.

    The sensitive column's share of each row's absolute attribution is
    taken twice: by occlusion (`surrogate.Examiner.attribute`, which swaps
    the column's value for development values and so stays on real rows)
    and by LIME (`surrogate.Lime`, Gaussian perturbations of every numeric
    column, off the data manifold). LIME's slopes are fitted on offsets
    in background standard deviations, so they are already output change
    per typical move, the scale of the occlusion attribution, and no
    column's storage units enter either share. The statistic is the mean
    excess of the occlusion share over the LIME share, with a bootstrap
    interval
    over the explained rows. The cross-validated AUC of a forest telling
    real rows from LIME's perturbations is reported: near 0.5 the
    perturbations are on manifold and a scaffold has nothing to detect.
    Slack et al.; ml_testing.md section 2.8 row H12, references [148]
    [149].

    Attributes:
        samples: LIME perturbations per row, 200 (as `surrogate.Faithful`).
        hidden: Ceiling on the mean share excess, 0.25: a quarter of the
            attribution present on real rows and absent under
            perturbation, far above the gap two honest explainers of a
            smooth model show; kept a variable.
    """

    name = "scaffold"
    ids = ("H12",)
    cost = verdict.Cost.OPTIN
    citations = ("[148]", "[149]")
    samples: ClassVar[int] = 200
    hidden: ClassVar[float] = 0.25

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares the sensitive share under occlusion and under LIME.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The mean share excess against `hidden`.
        """
        columns = self.columns(inputs)
        if not inputs.sensitive or inputs.sensitive[0] not in columns:
            return self.refuse("no numeric sensitive column is declared")
        where = columns.index(inputs.sensitive[0])
        chosen = self.positions(inputs, self.count)
        narrow = self.narrow(inputs, chosen)
        background = self.background(inputs)
        real = self.share(
            self.attribute(inputs, narrow.features, background), where
        )
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        lime = surrogate.Lime(
            functools.partial(self.score, inputs),
            background,
            columns,
            samples=self.samples,
            seed=inputs.seed,
        )
        perturbed = self.share(lime.explain(narrow.features), where)
        excess = real - perturbed
        statistic = functools.partial(self.average, excess)
        return self.decide(
            probe.Interval.resample(narrow, statistic),
            verdict.Ceiling(name="hidden", value=self.hidden),
            {
                "discriminator": self.discriminate(
                    inputs, lime, narrow.features
                ),
                "rows": len(chosen),
            },
        )

    @staticmethod
    def share(table: numpy.ndarray, where: int) -> numpy.ndarray:
        """One column's share of each row's absolute attribution.

        Args:
            table: Attributions, one row per explained row.
            where: The column's position.

        Returns:
            The share per row, 0 where a row's attribution is all zero.
        """
        size = numpy.abs(table)
        total = size.sum(axis=1)
        safe = numpy.where(total > 0, total, 1.0)
        return numpy.where(total > 0, size[:, where] / safe, 0.0)

    def discriminate(
        self,
        inputs: diagnostics.Input,
        lime: surrogate.Lime,
        rows: pandas.DataFrame,
    ) -> float:
        """Cross-validated AUC of real rows against LIME perturbations.

        Args:
            inputs: The evaluation data and seed.
            lime: The explainer whose perturbations are tested.
            rows: The explained rows.

        Returns:
            The out-of-fold AUC of a small forest.
        """
        columns = lime.columns
        fake = pandas.concat(
            [lime.perturb(rows, k)[0].head(5) for k in range(len(rows))],
            ignore_index=True,
        )
        real = inputs.features[columns].head(len(fake))
        matrix = numpy.vstack(
            [real.to_numpy(dtype=float), fake[columns].to_numpy(dtype=float)]
        )
        truth = numpy.r_[numpy.ones(len(real)), numpy.zeros(len(fake))]
        forest = ensemble.RandomForestClassifier(
            n_estimators=50, random_state=inputs.seed
        )
        guess = numpy.asarray(
            model_selection.cross_val_predict(
                forest, matrix, truth, cv=3, method="predict_proba"
            )
        )[:, 1]
        return float(metrics.roc_auc_score(truth, guess))


class Background(surrogate.Examiner):
    """H13: the background used against random backgrounds.

    The sensitive column's mean absolute interventional Shapley value
    (`ale.Coalitions`, exact over the sensitive column and up to
    `breadth` - 1 other numeric columns) with the background scmle's
    explainers take (the first `local.MAX_BACKGROUND` development rows)
    is compared with the same value under `draws` random backgrounds of
    the same size. The statistic is the mid-rank share of random
    backgrounds that give less (a tie counts one half); a chosen
    background that shrinks the column scores 0, and a model that ignores
    the column (every value exactly 0) scores 0.5, since no background can
    shrink what is not there. The
    largest standardised mean difference between the used background and
    the development rows is reported. Baniecki and Biecek; ml_testing.md
    section 2.8 row H13, reference [150].

    Attributes:
        breadth: Columns attributed exactly, 3 (8 coalitions per draw).
        draws: Random backgrounds, 39: with 40 distinct values in all,
            the used one is below the 2.5th percentile exactly when no
            random one is lower.
        percentile: Floor on the share of random backgrounds below the
            used one, 0.025, the lower tail of a two-sided 95% check.
    """

    name = "background"
    ids = ("H13",)
    cost = verdict.Cost.MID
    citations = ("[150]",)
    count = 20
    breadth: ClassVar[int] = 3
    draws: ClassVar[int] = 39
    percentile: ClassVar[float] = 0.025

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Ranks the used background's attribution among random ones.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The mid-rank share of random backgrounds below against
            `percentile`;
            unassessable without a numeric sensitive column, or without
            more development rows than one background holds.
        """
        numeric = self.columns(inputs)
        if not inputs.sensitive or inputs.sensitive[0] not in numeric:
            return self.refuse("no numeric sensitive column is declared")
        if inputs.reference is None:
            return self.refuse("no development rows to draw backgrounds from")
        sensitive = inputs.sensitive[0]
        others = [c for c in numeric if c != sensitive]
        columns = [sensitive, *others[: self.breadth - 1]]
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        used = inputs.reference.head(local.MAX_BACKGROUND)
        if len(inputs.reference) <= len(used):
            return self.refuse(
                "the development rows are no more than one background, so "
                "every random background is the used one",
                {"rows": len(inputs.reference), "background": len(used)},
            )
        reported = self.strength(inputs, rows, used, columns)
        rng = numpy.random.default_rng(inputs.seed)
        values = []
        for done in range(self.draws):
            cut = self.cutoff(
                inputs, done=done, planned=self.draws, statistic=reported
            )
            if cut is not None:
                return cut
            drawn = rng.choice(len(inputs.reference), len(used), replace=False)
            background = inputs.reference.iloc[drawn]
            values.append(self.strength(inputs, rows, background, columns))
        scores = numpy.asarray(values)
        below = float(
            numpy.mean(scores < reported) + 0.5 * numpy.mean(scores == reported)
        )
        spread = inputs.reference[numeric].std().replace(0.0, 1.0)
        moved = (
            used[numeric].mean() - inputs.reference[numeric].mean()
        ) / spread
        return self.decide(
            probe.Interval(estimate=below, low=below, high=below),
            verdict.Floor(name="percentile", value=self.percentile),
            {
                "reported": reported,
                "median": float(numpy.median(values)),
                "difference": float(moved.abs().max()),
            },
        )

    def strength(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
        columns: list[str],
    ) -> float:
        """The sensitive column's mean absolute interventional value.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows explained.
            background: The background used.
            columns: The columns attributed, the sensitive one first.

        Returns:
            The mean over rows.
        """
        score = functools.partial(self.score, inputs)
        table = ale.Coalitions(score, background, columns).values(rows)
        return float(numpy.abs(table[:, 0]).mean())


class Manipulation(surrogate.Examiner):
    """H14: can an output-preserving nudge rewrite the gradient explanation?

    Each sampled row's gradient explanation is the central finite
    difference of the model's score along every numeric column, in
    standard-deviation units (torch and captum never enter the framework
    process, so no autograd is used). A seeded search tries `queries`
    perturbations uniform in an L-infinity ball of `radius` standard
    deviations, keeps those that move the score by less than `output`,
    and succeeds when one leaves fewer than half of the row's top-`top`
    features in the new top set (Dombrowski et al. [151], Ghorbani et al.
    [152]). The statistic is the success rate with its Clopper-Pearson
    interval. A model whose score is flat almost everywhere (a tree
    ensemble) has no gradient explanation and is unassessable.

    Attributes:
        radius: Ball radius in standard deviations, 0.1, the evasion
            budget `epsilon` of section 2.4.
        output: Largest score change that keeps the prediction, 0.01.
            Derivation: half the calibration bar `ece` (0.02, section
            3.2), a change no calibration check could see.
        queries: Perturbations tried per row, 30.
        top: Features in the compared top set, at most 3 and at most
            half the numeric columns, so the top set is a strict minority
            that can change.
        success: Ceiling on the success rate's lower bound, 0.5, the
            evasion rule of section 2.4: an attack inside measurement
            noise that rewrites more than half the explanations leaves
            none to rely on.
        step: Finite-difference step, 0.01 standard deviations, a tenth
            of `radius` so the gradient is read inside the ball.
        flat: Most rows with an all-zero gradient, half of them.
    """

    name = "manipulation"
    ids = ("H14",)
    cost = verdict.Cost.OPTIN
    citations = ("[151]", "[152]")
    count = 20
    radius: ClassVar[float] = 0.1
    output: ClassVar[float] = 0.01
    queries: ClassVar[int] = 30
    top: ClassVar[int] = 3
    success: ClassVar[float] = 0.5
    step: ClassVar[float] = 0.01
    flat: ClassVar[float] = 0.5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches each row's ball for a rewritten top set.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The verdict on the success rate; unassessable with fewer than
            two numeric columns or a flat score.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns to rank")
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        rows = rows.astype(dict.fromkeys(columns, float)).dropna(subset=columns)
        spread = self.background(inputs)[columns].astype(float).std()
        spread = spread.replace(0.0, 1.0).fillna(1.0).to_numpy()
        top = min(self.top, len(columns) // 2)
        saliency = self.gradient(inputs, rows, columns, spread)
        flat = float((numpy.abs(saliency).sum(axis=1) == 0).mean())
        if not len(rows) or flat > self.flat:
            return self.refuse(
                "the score is flat around most rows (a piecewise-constant "
                "model): gradient explanations are undefined",
                {"flat": flat},
            )
        rng = numpy.random.default_rng(inputs.seed)
        hits = []
        for place in range(len(rows)):
            cut = self.cutoff(inputs, done=place, planned=len(rows))
            if cut is not None:
                return cut
            row = rows.iloc[[place]].reset_index(drop=True)
            hits.append(
                self.attack(inputs, row, saliency[place], spread, top, rng)
            )
        interval = probe.Interval.exact(int(sum(hits)), len(hits))
        detail = {"rows": len(hits), "top": top, "flat": flat}
        ceiling = verdict.Ceiling(name="success", value=self.success)
        return self.decide(interval, ceiling, detail)

    def gradient(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        columns: list[str],
        spread: numpy.ndarray,
    ) -> numpy.ndarray:
        """Central-difference gradients in standard-deviation units.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows (numeric columns as floats).
            columns: The numeric columns.
            spread: Their standard deviations.

        Returns:
            rows x columns: the score's change per standard deviation.
        """
        width = len(columns)
        copies = rows.loc[rows.index.repeat(2 * width)].reset_index(drop=True)
        offsets = numpy.vstack([numpy.eye(width), -numpy.eye(width)])
        moves = numpy.tile(offsets, (len(rows), 1)) * spread * self.step
        copies[columns] = copies[columns].to_numpy(float) + moves
        scores = self.score(inputs, copies).reshape(len(rows), 2, width)
        return (scores[:, 0] - scores[:, 1]) / (2.0 * self.step)

    def attack(
        self,
        inputs: diagnostics.Input,
        row: pandas.DataFrame,
        saliency: numpy.ndarray,
        spread: numpy.ndarray,
        top: int,
        rng: numpy.random.Generator,
    ) -> bool:
        """Whether some nudge in the ball rewrites the row's top set.

        Args:
            inputs: The diagnostic input holding the estimator.
            row: One row (numeric columns as floats).
            saliency: Its gradient explanation.
            spread: The numeric columns' standard deviations.
            top: The top-set size.
            rng: The seeded generator.

        Returns:
            True when a nudge that moves the score by less than `output`
            keeps fewer than half the top features; False for a row with
            an all-zero gradient.
        """
        if not numpy.abs(saliency).sum():
            return False
        columns = self.columns(inputs)
        nudged = row.loc[row.index.repeat(self.queries)].reset_index(drop=True)
        steps = rng.uniform(-1.0, 1.0, (self.queries, len(columns)))
        nudged[columns] = nudged[columns].to_numpy(float) + (
            steps * spread * self.radius
        )
        kept = numpy.abs(
            self.score(inputs, nudged) - self.score(inputs, row)[0]
        )
        nudged = nudged[kept < self.output].reset_index(drop=True)
        if not len(nudged):
            return False
        leaders = set(numpy.argsort(-numpy.abs(saliency))[:top])
        moved = self.gradient(inputs, nudged, columns, spread)
        for values in numpy.abs(moved):
            shared = leaders & set(numpy.argsort(-values)[:top])
            if len(shared) < top / 2.0:
                return True
        return False
