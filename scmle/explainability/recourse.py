"""H25: recourse manipulation and its disparity across protected groups.

A model can be trained so that the recourse it offers one group becomes
far cheaper from a point a small step away (Slack et al. [166]): an
adversary who controls the starting point then grants recourse
selectively. `Manipulable` compares the cost of the greedy recourse of
`counterfactual.Recourse` (through `anchors.Searching`) from each
rejected row with its cost from nudged starts nearby, and tests whether
the change differs between groups (plan/research/ml_testing.md section
2.8, H25). Opt-in by cost (section 3.3, `assurance.extended.explanations`).
"""

import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import anchors
from scmle.explainability import counterfactual
from scmle.explainability import surrogate

logger = logging.getLogger(__name__)


class Manipulable(anchors.Searching):
    """H25: recourse manipulation and its disparity across groups.

    Each sampled rejected row gets a recourse from the greedy search, and
    again from `draws` starts nudged uniformly inside an L-infinity ball
    of `radius` standard deviations over the actionable columns (the
    initializations). A row's log ratio is the log of the cheapest
    nudged recourse cost over the log of its own (costs floored at
    `floor`). A model trained to hand one group cheap recourse from a
    nearby point (Slack et al. [166]) shows a far lower ratio for that
    group; a permutation test of the spread of group mean log ratios
    (the group x perturbation interaction) fails at a p-value below
    `alpha`. Rows whose search fails are counted and left out.

    Attributes:
        draws: Nudged starts per row, 3.
        radius: Nudge radius in standard deviations, 0.1, the evasion
            budget `epsilon` of section 2.4.
        floor: Least recourse cost read, 0.01 (a hundredth of a column's
            spread), so a nudge that already crosses the boundary has a
            finite log ratio.
        alpha: Size of the permutation test, 0.05 (section 0).
        permutations: Label permutations, 999 (p in steps of 0.001).
        fewest: Fewest rows a group needs, 5. Derivation: the exact
            two-sided permutation test of 5 against 5 reaches p = 2 / 252
            = 0.008, a sixth of `alpha`.
    """

    name = "recourse_manipulation"
    ids = ("H25",)
    cost = verdict.Cost.OPTIN
    citations = ("[166]",)
    count = 40
    draws: ClassVar[int] = 3
    radius: ClassVar[float] = 0.1
    floor: ClassVar[float] = 0.01
    alpha: ClassVar[float] = 0.05
    permutations: ClassVar[int] = 999
    fewest: ClassVar[int] = 5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares recourse costs from each row and its nudged starts.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The permutation p-value against `alpha`; unassessable without
            a sensitive column or with a group under `fewest` rows.
        """
        if blocked := self.blocker(inputs):
            return self.refuse(blocked)
        column = next((c for c in inputs.sensitive if c in inputs.features), "")
        if not column:
            return self.refuse("no sensitive column to compare groups by")
        actionable = self.actionable(inputs)
        spread = (
            self.development(inputs)[actionable].astype(float).std().fillna(0.0)
        )
        search = self.engine(inputs)
        rng = numpy.random.default_rng(inputs.seed)
        chosen = self.rejected(inputs)
        ratios, groups, failed = [], [], 0
        for done, position in enumerate(chosen):
            if (
                cut := self.cutoff(inputs, done=done, planned=len(chosen))
            ) is not None:
                return cut
            row = inputs.features.iloc[position].to_dict()
            own = search.search(row)
            costs: list[float | None] = []
            while len(costs) < self.draws:
                costs.append(self.nudged(inputs, search, row, spread, rng))
            found = [c for c in costs if c is not None]
            if not own.found or not found:
                failed += 1
                continue
            low = max(min(found), self.floor)
            ratios.append(
                numpy.log(low) - numpy.log(max(own.distance, self.floor))
            )
            groups.append(inputs.features[column].iloc[position])
        return self.compare(
            numpy.asarray(ratios), numpy.asarray(groups), failed, rng
        )

    def nudged(
        self,
        inputs: diagnostics.Input,
        search: counterfactual.Recourse,
        row: dict[str, Any],
        spread: pandas.Series,
        rng: numpy.random.Generator,
    ) -> float | None:
        """The recourse cost from one nudged start, measured from the row.

        Args:
            inputs: The fitted candidate.
            search: The recourse search.
            row: The original row.
            spread: The actionable columns' standard deviations.
            rng: The seeded generator.

        Returns:
            The cost of the recourse found from the nudged start, priced
            against the original row; 0 when the nudge alone is accepted;
            None when the search fails.
        """
        start = dict(row)
        for label, scale in spread.items():
            column = str(label)
            start[column] = (
                float(row[column]) + rng.uniform(-1, 1) * scale * self.radius
            )
        if self.reached(inputs, pandas.DataFrame([start]))[0]:
            return 0.0
        found = search.search(start)
        return search.distance(row, dict(found.row)) if found.found else None

    def compare(
        self,
        ratios: numpy.ndarray,
        groups: numpy.ndarray,
        failed: int,
        rng: numpy.random.Generator,
    ) -> verdict.Verdict:
        """Permutation test of the spread of group mean log ratios.

        Args:
            ratios: One log ratio per row with recourse.
            groups: The sensitive group of each.
            failed: Rows whose search failed.
            rng: The seeded generator.

        Returns:
            The verdict.
        """
        levels, sizes = numpy.unique(groups, return_counts=True)
        detail: dict[str, Any] = {"rows": len(ratios), "failed": failed}
        if len(levels) < surrogate.PAIR or sizes.min() < self.fewest:
            return self.refuse(
                f"fewer than two groups of {self.fewest} rows with recourse",
                detail,
            )
        observed = self.spread(ratios, groups, levels)
        drawn: list[float] = []
        while len(drawn) < self.permutations:
            drawn.append(self.spread(ratios, rng.permutation(groups), levels))
        pvalue = (1 + sum(value >= observed for value in drawn)) / (
            self.permutations + 1
        )
        detail["ratio"] = {
            str(level): float(numpy.exp(ratios[groups == level].mean()))
            for level in levels
        }
        detail["spread"] = observed
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )

    @staticmethod
    def spread(
        ratios: numpy.ndarray, groups: numpy.ndarray, levels: numpy.ndarray
    ) -> float:
        """The largest minus the smallest group mean log ratio.

        Args:
            ratios: The log ratios.
            groups: Their groups.
            levels: The distinct groups.

        Returns:
            The spread.
        """
        means = [ratios[groups == level].mean() for level in levels]
        return float(max(means) - min(means))
