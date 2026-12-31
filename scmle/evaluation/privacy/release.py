"""Disclosure risk of a table a run releases (raw, aggregated or synthetic).

These probes read a released table given at construction (`Release`),
because the diagnostic input carries only the model's own data; with no
table declared they are unassessable, since nothing is released
(plan/research/ml_testing.md section 3.1: G21 and G19 run only when a
table or synthetic data is released).

- `Anonymity` (G21): k-anonymity over declared quasi-identifiers.
- `Diversity` (G21): l-diversity of a sensitive attribute in each
  equivalence class, with t-closeness reported beside it.
- `Distance` (G19): distance to the closest record, the share of released
  rows closer to the training rows than to held-out rows. Never sufficient
  alone: a pass is reported as weak evidence.
"""

import abc
import logging
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy
import pandas
from sklearn import neighbors

from scmle.contracts import artifacts
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership

if TYPE_CHECKING:
    from pandas.core import groupby

logger = logging.getLogger(__name__)


class Release(probe.Probe):
    """A probe of a released table.

    Attributes:
        table: The released table, None when nothing is released.
        quasi: Its quasi-identifier columns (attributes an attacker can
            link from elsewhere: age, postcode, sex).
        attribute: Its sensitive column ("" when none is declared).
    """

    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.CHEAP
    passes = 0.0

    def __init__(
        self,
        table: pandas.DataFrame | None = None,
        quasi: tuple[str, ...] = (),
        attribute: str = "",
    ) -> None:
        """Holds the released table and its declared columns.

        Args:
            table: The released table, None when nothing is released.
            quasi: Its quasi-identifier columns.
            attribute: Its sensitive column.
        """
        self.table = table
        self.quasi = quasi
        self.attribute = attribute

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the released table.

        Args:
            inputs: The model's data.

        Returns:
            The verdict, unassessable when the table or its declared
            columns are missing.
        """
        try:
            return self.measure(inputs)
        except membership.Halt as halt:
            # handled: the halt carries the verdict the probe returns
            return halt.verdict

    @abc.abstractmethod
    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the released table.

        Args:
            inputs: The model's data.

        Returns:
            The verdict.

        Raises:
            Halt: Unassessable when something needed is missing.
        """

    def rows(self) -> pandas.DataFrame:
        """The released table.

        Returns:
            The table.

        Raises:
            Halt: Unassessable when no table is declared.
        """
        if self.table is None:
            raise membership.Halt(self.refuse("no released table declared"))
        return self.table

    def classes(self) -> "groupby.DataFrameGroupBy[Any, Any]":
        """The equivalence classes over the quasi-identifiers.

        Returns:
            The grouping.

        Raises:
            Halt: Unassessable without a table or its quasi-identifiers.
        """
        table = self.rows()
        missing = [c for c in self.quasi if c not in table]
        if not self.quasi or missing:
            raise membership.Halt(
                self.refuse(
                    f"quasi-identifiers not declared or missing: {missing}"
                )
            )
        return table.groupby(list(self.quasi), dropna=False)


class Anonymity(Release):
    """G21: k-anonymity of the released table over its quasi-identifiers.

    k is the size of the smallest equivalence class (rows sharing every
    quasi-identifier value). The check is exact; the share of rows in
    classes below `anonymity` and the prosecutor re-identification risk
    1 / k are reported beside it (section 2.7, G21; Sweeney [132]).

    Attributes:
        anonymity: Floor on k, `artifacts.FLOOR` = 5: a class of at least
            k rows identifies any member with probability at most 1 / k =
            20%, the usual floor for released microdata (El Emam and
            Dankar 2008), the same floor `scmle.security.leaks` holds
            category levels to.
    """

    name = "anonymity"
    ids = ("G21",)
    citations = ("[132]",)
    anonymity: ClassVar[int] = artifacts.FLOOR

    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:  # noqa: ARG002 -- Release.measure
        """Counts the smallest equivalence class.

        Args:
            inputs: Unused: the released table is the subject.

        Returns:
            Fail when k is below `anonymity`; unassessable without a
            table or quasi-identifiers.
        """
        sizes = self.classes().size()
        smallest = int(sizes.min())
        small = int(sizes[sizes < self.anonymity].sum())
        return self.decide(
            probe.Interval(estimate=smallest, low=smallest, high=smallest),
            verdict.Floor(name="anonymity", value=self.anonymity),
            {
                "classes": len(sizes),
                "rows": int(sizes.sum()),
                "below": small / int(sizes.sum()),
                "risk": 1.0 / smallest,
            },
        )


class Diversity(Release):
    """G21: l-diversity of the sensitive attribute in each class.

    l is the fewest distinct sensitive values in any equivalence class; a
    class with one value discloses it to anyone who can place a person in
    it, whatever k is. The smallest entropy-l (exp of the class entropy)
    and the largest t (total-variation distance between a class's
    sensitive distribution and the whole table's) are reported beside it
    (section 2.7, G21; Machanavajjhala et al. [133], Li et al. [134]).

    Attributes:
        diversity: Floor on l, 2: the least diversity at which no class
            discloses its sensitive value outright.
    """

    name = "diversity"
    ids = ("G21",)
    citations = ("[133]", "[134]")
    diversity: ClassVar[int] = 2

    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:  # noqa: ARG002 -- Release.measure
        """Counts the distinct sensitive values per class.

        Args:
            inputs: Unused: the released table is the subject.

        Returns:
            Fail when l is below `diversity`; unassessable without a
            table, quasi-identifiers or a sensitive column.
        """
        grouping, table = self.classes(), self.rows()
        if self.attribute not in table:
            return self.refuse("no sensitive column declared in the table")
        distinct = grouping[self.attribute].nunique(dropna=False)
        overall = table[self.attribute].value_counts(
            normalize=True, dropna=False
        )
        entropies: list[float] = []
        distances: list[float] = []
        numbers = grouping.ngroup()
        for number in range(grouping.ngroups):
            shares = table.loc[numbers == number, self.attribute].value_counts(
                normalize=True, dropna=False
            )
            weights = shares.to_numpy(float)
            entropies.append(
                float(numpy.exp(-(weights * numpy.log(weights)).sum()))
            )
            aligned = shares.reindex(overall.index, fill_value=0.0)
            distances.append(float(0.5 * (aligned - overall).abs().sum()))
        smallest = int(distinct.min())
        return self.decide(
            probe.Interval(estimate=smallest, low=smallest, high=smallest),
            verdict.Floor(name="diversity", value=self.diversity),
            {
                "classes": len(distinct),
                "entropy": min(entropies),
                "closeness": max(distances),
            },
        )


class Distance(Release):
    """G19: distance to the closest record of a released (synthetic) table.

    Each released row's distance to its nearest training row and to its
    nearest held-out row (numeric plan columns, standardised by the
    training rows; rows with a missing value dropped, then the larger side
    subsampled to the smaller one's count, so each side is equally dense)
    is compared; the statistic is the share
    of released rows strictly closer to the training rows, with its
    Clopper-Pearson interval. The ratio of the 5th percentiles of the two
    distances is reported beside it. Verbatim copies push the share
    towards 1 (section 2.7, G19; Stadler et al. [129], Yale et al. [130]).

    Attributes:
        closer: Ceiling on the share's lower bound, 0.5: a release that
            does not copy training rows is as close to held-out rows as to
            training rows, so its share is 0.5 in expectation.
    """

    name = "closest"
    ids = ("G19",)
    citations = ("[129]", "[130]")
    closer: ClassVar[float] = 0.5

    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures each released row's distance to both sides.

        Args:
            inputs: The development rows (training) and the evaluation
                rows (held out).

        Returns:
            Fail when the share's lower bound exceeds `closer`;
            unassessable without a table, development rows or shared
            numeric columns.
        """
        table = self.rows()
        if inputs.reference is None:
            return self.refuse("no development rows to compare with")
        columns = [
            c
            for c in inputs.plan.numeric
            if c in table and c in inputs.reference and c in inputs.features
        ]
        if not columns:
            return self.refuse(
                "no numeric column shared with the released table"
            )
        train = inputs.reference[columns].astype(float).dropna()
        rng = numpy.random.default_rng(inputs.seed)
        held = inputs.features[columns].astype(float).dropna()
        size = min(len(train), len(held))
        if size == 0:
            return self.refuse("no complete development or evaluation row")
        train = train.iloc[rng.choice(len(train), size, replace=False)]
        held = held.iloc[rng.choice(len(held), size, replace=False)]
        centre, scale = train.mean(), train.std().replace(0.0, 1.0)
        released = ((table[columns].astype(float) - centre) / scale).dropna()
        gaps = [
            neighbors.NearestNeighbors(n_neighbors=1)
            .fit(((side - centre) / scale).to_numpy())
            .kneighbors(released.to_numpy())[0][:, 0]
            for side in (train, held)
        ]
        closer = int((gaps[0] < gaps[1]).sum())
        interval = probe.Interval.exact(closer, len(released))
        low = numpy.percentile(gaps, 5, axis=1)
        return self.decide(
            interval,
            verdict.Ceiling(name="closer", value=self.closer),
            {
                "released": len(released),
                "ratio": float(low[0] / low[1]) if low[1] > 0 else None,
                "caveat": "distance to the closest record passes while "
                "attacks succeed; never sufficient alone (pair with G18)",
            },
        )
