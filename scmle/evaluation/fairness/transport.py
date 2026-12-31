"""C16: optimal-transport distance between groups, by AIF360's ot_distance.

AIF360's `aif360.sklearn.metrics.ot_distance` (on POT) gives, for each
group of a sensitive column, the Wasserstein-1 distance between the group's
outcome mass and its score mass (decision L2: the metric is AIF360's, never
re-implemented). Both masses are normalised to one, so a group's distance is
of order one over its size; `Transport` multiplies it by the group's size,
so groups of different sizes compare on one scale, and takes the spread
between the groups. scmle adds the bootstrap interval, the permutation null
of the catalogue row (group labels shuffled) and its p-value.
"""

import dataclasses
import logging
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Masses:
    """The rows AIF360's distance reads, for one sensitive column.

    Attributes:
        truth: 1 for a positive outcome, else 0.
        scores: The positive-class probability.
        codes: The column's group code per row.
    """

    truth: numpy.ndarray
    scores: numpy.ndarray
    codes: numpy.ndarray

    def spread(self, positions: numpy.ndarray, codes: numpy.ndarray) -> float:
        """The size-scaled distance of the farthest group less the nearest.

        Args:
            positions: Row positions (repeats allowed).
            codes: The group code per row (the column's, or a shuffle).

        Returns:
            The spread; NaN when a group is missing from the rows or holds
            one outcome only (its outcome mass is then undefined).
        """
        truth, scores = self.truth[positions], self.scores[positions]
        groups = codes[positions]
        present = numpy.unique(codes)
        for code in present:
            inside = truth[groups == code]
            if inside.size == 0 or inside.min() == inside.max():
                return float("nan")
        metrics = library.Library.load("aif360.sklearn.metrics")
        found = metrics.ot_distance(
            pandas.Series(truth),
            pandas.Series(scores),
            prot_attr=pandas.Series(groups),
        )
        scaled = [
            float(found[code]) * (groups == code).sum() for code in present
        ]
        return float(max(scaled) - min(scaled))

    def measure(self, positions: numpy.ndarray) -> float | None:
        """The spread under the column's own groups, for the bootstrap.

        Args:
            positions: Row positions (repeats allowed).

        Returns:
            The spread, None when it is undefined on these rows.
        """
        value = self.spread(positions, self.codes)
        return value if numpy.isfinite(value) else None


class Transport(audit.Audit):
    """C16: the group spread of AIF360's optimal-transport distance.

    Catalogue C16 [52], binary arm: for each sensitive column, AIF360's
    per-group Wasserstein-1 distance between outcomes and scores, scaled by
    group size, and its spread between groups (`Masses.spread`). The
    column with the smallest permutation p-value decides: its spread, with
    a bootstrap interval over the evaluation rows, is held to the
    (1 - `alpha` / columns) quantile of its permutation null (`Ceiling`
    named "null"), so it fails only when the interval lies wholly above
    what shuffled group labels give. The p-value (Holm across columns) is
    in `detail["pvalue"]`. AIF360's distance needs two outcomes per group,
    so the regression and survival arms of the row are not defined here
    (unassessable by task).

    Attributes:
        permutations: Shuffles of the group labels, 200. Derivation: the
            p-value's resolution is 1 / 201 < `alpha` / 4, and the 0.95
            quantile of 200 draws has a Monte Carlo error near 0.015 in
            probability.
        rows: Evaluation rows measured, 1000: AIF360's distance builds an
            n x n cost matrix per group, about 11 ms at 1000 rows, so the
            bootstrap and the null stay within a MID budget.
    """

    name = "fairness_transport"
    ids = ("C16",)
    cost = verdict.Cost.MID
    citations = ("[52]",)
    tasks = diagnostics.BINARY_ONLY
    permutations: ClassVar[int] = 200
    rows: ClassVar[int] = 1000

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the spread and holds it to the permutation null.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without probabilities, without a
            usable sensitive column, or with too few scorable resamples.
        """
        if not hasattr(inputs.estimator, "predict_proba"):
            return self.refuse("the classifier gives no class probabilities")
        try:
            coding = self.code(inputs.features, inputs.sensitive)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        sampled = self.sampled(inputs)
        positions = sampled.features.index.to_numpy()
        found = numpy.asarray(inputs.estimator.predict_proba(sampled.features))
        column = list(inputs.estimator.classes_).index(inputs.positive)
        truth = (sampled.target == inputs.positive).to_numpy(dtype=float)
        rng = numpy.random.default_rng([inputs.seed, 16])
        tested = []
        for attribute in coding.attributes:
            masses = Masses(
                truth=truth,
                scores=found[:, column],
                codes=coding.frame[attribute.name].to_numpy()[positions],
            )
            null = self.null(inputs, masses, rng)
            if null is None:
                return self.truncate(
                    done=len(tested),
                    planned=len(coding.attributes),
                    statistic=None,
                    low=None,
                    high=None,
                    threshold=None,
                    detail={"permutations": self.permutations},
                )
            tested.append((attribute.name, masses, null))
        return self.judge(sampled, tested)

    def sampled(self, inputs: diagnostics.Input) -> diagnostics.Input:
        """The evaluation rows capped at `rows`, by a seeded draw.

        Args:
            inputs: The evaluation data.

        Returns:
            The inputs over at most `rows` rows, in their order, keeping
            their original index (positions in the full frame), with the
            kept rows' entity groups and the temporal flag carried over, so
            the bootstrap still draws whole groups or circular blocks.
        """
        count = len(inputs.features)
        if count <= self.rows:
            kept = numpy.arange(count)
        else:
            rng = numpy.random.default_rng([inputs.seed, 1016])
            kept = numpy.sort(rng.choice(count, self.rows, replace=False))
        return dataclasses.replace(
            inputs,
            features=inputs.features.reset_index(drop=True).iloc[kept],
            target=inputs.target.reset_index(drop=True).iloc[kept],
            groups=(
                None
                if inputs.groups is None
                else inputs.groups.reset_index(drop=True).iloc[kept]
            ),
        )

    def null(
        self,
        inputs: diagnostics.Input,
        masses: Masses,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray | None:
        """The spreads under shuffled group labels.

        Args:
            inputs: The evaluation data (deadline).
            masses: One column's rows.
            rng: The source of the shuffles.

        Returns:
            The finite permuted spreads; None when the deadline passed.
        """
        everything = numpy.arange(len(masses.truth))
        drawn = []
        for done in range(self.permutations):
            if done % 50 == 0 and inputs.expired():
                return None
            drawn.append(
                masses.spread(everything, rng.permutation(masses.codes))
            )
        values = numpy.asarray(drawn, dtype=float)
        return values[numpy.isfinite(values)]

    def judge(
        self,
        sampled: diagnostics.Input,
        tested: list[tuple[str, Masses, numpy.ndarray]],
    ) -> verdict.Verdict:
        """Holds the column with the smallest p-value to its null quantile.

        Args:
            sampled: The measured rows.
            tested: Per column: its name, rows and permutation null.

        Returns:
            The verdict, `detail["pvalue"]` Holm-adjusted across columns.
        """
        everything = numpy.arange(len(sampled.features))
        reports = []
        for name, masses, null in tested:
            observed = masses.spread(everything, masses.codes)
            exceed = int((null >= observed).sum()) if len(null) else 0
            pvalue = (1 + exceed) / (1 + len(null))
            reports.append((pvalue, name, masses, null, observed))
        pvalue, name, masses, null, observed = min(reports, key=lambda r: r[0])
        if not numpy.isfinite(observed) or not len(null):
            return self.refuse(
                f"every group of {name!r} needs both outcomes for a distance"
            )
        level = 1.0 - self.alpha / len(tested)
        bar = verdict.Ceiling(
            name="null", value=float(numpy.quantile(null, level))
        )
        interval = probe.Interval.resample(sampled, masses.measure)
        detail = {
            "column": name,
            "spread": observed,
            "pvalue": min(1.0, pvalue * len(tested)),
            "permutations": len(null),
            "rows": len(everything),
            "columns": {r[1]: r[0] for r in reports},
        }
        return self.decide(interval, bar, detail)
