"""Difference in differences with group-time effects and an event study.

Estimator in the spirit of Callaway and Sant'Anna (2021, Journal of
Econometrics): for each adoption group `g` and period `t`, the effect is the
change of the group's mean outcome from its base period (the last period
before adoption) to `t`, minus the same change among never-treated units.
Never-treated units are the only comparison group, so units that are already
treated never serve as controls. No covariates are used (the unconditional
parallel-trends version). Aggregations use group-size weights; their variance
follows from the unit-level decomposition below, which is exact for fixed
weights:

    theta = sum_g mean_{i in g}(a_i^g) - mean_{i never}(c_i),
    var   = sum_g var(a^g) / n_g + var(c) / n_c.

Joint tests. A Wald statistic `b' V^-1 b` built on the plug-in `V` is
heavier-tailed than chi-square when each block has about twenty units: on
the staggered calibration panel (two cohorts and twenty never-treated units
of twenty each) the chi-square reference rejected a true null at 0.062 for
the three pre-periods and 0.092 for all six coefficients (1500 trials, plan
claim C3 R7). `Joint` refers the statistic to Hotelling's scaled F with the
degrees of freedom of the modified Nel and Van der Merwe test (Krishnamoorthy
and Yu 2004, Statistics and Probability Letters 66(2), 161-169), extended
from two samples to the cohort and never-treated blocks of `V`.

Sensitivity. Pre-trend tests are low powered (Roth 2022), so the pre-trend
Wald test is descriptive. The gating quantity is a simplified relative-
magnitudes bound in the spirit of Rambachan and Roth (2023, Review of
Economic Studies 90(5)): the post-treatment trend difference may change per
period by at most `M` times the largest pre-period change, so the bias at
event time `e >= 0` is at most `(e + 1) M J` with `J` the largest absolute
change between consecutive pre-period coefficients (the coefficient at -1 is
zero by construction). The reported set is the confidence interval widened by
the average bound. This is NOT the HonestDiD conditional or fixed-length
procedure: it ignores the noise in `J`; its coverage under planted violations
is measured in the certificate, and the literature details above were not
re-verified against the papers in this environment.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import itertools
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_PERIODS = 3
MIN_NEVER_TREATED = 2


@dataclasses.dataclass(frozen=True)
class Joint:
    """Small-sample joint Wald test of event-study coefficients.

    The coefficient vector is a sum of independent block means (one block per
    adoption cohort, one for the never-treated units), so its plug-in
    covariance is ``V = sum_k V_k`` with ``V_k = S_k / n_k`` and ``S_k`` a
    sample covariance on ``n_k - 1`` degrees of freedom. The statistic
    ``T = b' V^-1 b`` is referred to ``nu q / (nu - q + 1) F(q, nu - q + 1)``
    with Krishnamoorthy and Yu's (2004) degrees of freedom

        nu = (q + q^2) / sum_k [tr((V_k V^-1)^2) + tr(V_k V^-1)^2] / (n_k - 1),

    which is invariant to affine transforms of the coefficients. As every
    ``n_k`` grows, ``nu`` grows and the reference tends to ``chi2(q)``.

    Attributes:
        blocks: Per independent block, the degrees of freedom of its sample
            covariance and its contribution ``V_k`` to the covariance of
            the coefficients, in event order.
    """

    blocks: tuple[tuple[float, tuple[tuple[float, ...], ...]], ...]

    @classmethod
    def build(
        cls,
        events: Sequence[int],
        groups: Sequence[Any],
        sizes: Mapping[Any, int],
        treated: Mapping[int, Mapping[Any, numpy.ndarray]],
        control: Mapping[int, numpy.ndarray],
    ) -> "Joint":
        """Splits the coefficient covariance into its independent blocks.

        Args:
            events: Event times.
            groups: Adoption periods, one per cohort.
            sizes: Number of units of each cohort.
            treated: Treated changes per event time and cohort.
            control: Never-treated changes per event time.

        Returns:
            The blocks; a cohort of one unit has no sample covariance and
            contributes no block (its variance is taken as zero, as before).
        """
        blocks = []
        for g in groups:
            if sizes[g] <= 1:
                continue
            present = [k for k, e in enumerate(events) if g in treated[e]]
            rows = numpy.zeros((sizes[g], len(events)))
            for k in present:
                rows[:, k] = treated[events[k]][g]
            share = numpy.zeros((len(events), len(events)))
            inner = numpy.cov(rows[:, present], rowvar=False, ddof=1)
            share[numpy.ix_(present, present)] = numpy.atleast_2d(inner)
            blocks.append((sizes[g] - 1.0, share / sizes[g]))
        rows = numpy.column_stack([control[e] for e in events])
        count = rows.shape[0]
        share = numpy.atleast_2d(numpy.cov(rows, rowvar=False, ddof=1))
        blocks.append((count - 1.0, share / count))
        return cls(
            tuple(
                (dof, tuple(tuple(float(v) for v in row) for row in part))
                for dof, part in blocks
            )
        )

    def covariance(self) -> numpy.ndarray:
        """Sums the blocks into the covariance of the coefficients.

        Returns:
            The events by events covariance matrix.
        """
        return numpy.sum(
            [numpy.asarray(part) for ignored, part in self.blocks], axis=0
        )

    def dof(self, rows: Sequence[int]) -> float:
        """Finds Krishnamoorthy and Yu's degrees of freedom on a subset.

        Args:
            rows: Positions of the tested coefficients.

        Returns:
            ``nu`` for the tested coefficients; infinity when no block has
            any variance on them.
        """
        q = len(rows)
        picked = numpy.ix_(rows, rows)
        inverse = numpy.linalg.pinv(self.covariance()[picked])
        spread = 0.0
        for dof, part in self.blocks:
            product = numpy.asarray(part)[picked] @ inverse
            spread += (
                numpy.trace(product @ product) + numpy.trace(product) ** 2
            ) / dof
        return float("inf") if spread <= 0.0 else (q + q * q) / spread

    def test(self, gap: Sequence[float], rows: Sequence[int]) -> float | None:
        """Tests that the coefficients at `rows` sit at their hypothesis.

        Args:
            gap: Estimate minus hypothesis of each tested coefficient.
            rows: Positions of the tested coefficients.

        Returns:
            The p-value of the scaled F reference, or None when
            ``nu - q + 1`` is not positive (fewer units per block than
            tested coefficients leave no denominator degrees of freedom).
        """
        q = len(rows)
        beta = numpy.asarray(gap, dtype=float)
        picked = numpy.ix_(rows, rows)
        stat = float(beta @ numpy.linalg.pinv(self.covariance()[picked]) @ beta)
        nu = self.dof(rows)
        if not numpy.isfinite(nu):
            return float(stats.chi2.sf(stat, q))
        denominator = nu - q + 1.0
        if denominator <= 0.0:
            logger.info(
                "joint test skipped: %d coefficients, %.2f degrees of freedom",
                q,
                nu,
            )
            return None
        return float(stats.f.sf(stat * denominator / (nu * q), q, denominator))


@dataclasses.dataclass(frozen=True)
class Estimate:
    """Group-time difference in differences.

    Attributes:
        estimate: Overall ATT (group-size-weighted post cells).
        se: Its standard error.
        low: Lower interval limit.
        high: Upper interval limit.
        level: Confidence level.
        groups: Adoption period to unit count.
        untreated: Never-treated units.
        events: Event times, in increasing order.
        coefficients: Event-study coefficient per event time.
        ses: Standard error per event time.
        covariance: Covariance matrix of the coefficients.
        pretrend: Small-sample Wald p-value (`Joint.test`) of the
            pre-period coefficients, if any.
        drift: `J`, largest consecutive pre-period change, or None
            when fewer than two pre-periods exist.
        horizon: Group-size-weighted mean of `e + 1` over the post
            cells (bias multiplier).
        blocks: The independent covariance blocks of the coefficients
            (`Joint.blocks`), so a caller can run the small-sample joint
            test with `joint`.
    """

    estimate: float
    se: float
    low: float
    high: float
    level: float
    groups: dict[str, int]
    untreated: int
    events: tuple[int, ...]
    coefficients: tuple[float, ...]
    ses: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    pretrend: float | None
    drift: float | None
    horizon: float
    blocks: tuple[tuple[float, tuple[tuple[float, ...], ...]], ...]

    def joint(
        self, truth: Sequence[float], events: Sequence[int]
    ) -> float | None:
        """Tests that the coefficients at `events` equal `truth` jointly.

        Args:
            truth: The hypothesised coefficient of each event time.
            events: The tested event times, each one of `self.events`.

        Returns:
            The small-sample p-value of `Joint.test`, or None when the
            blocks leave no denominator degrees of freedom.
        """
        rows = [self.events.index(e) for e in events]
        gap = [
            self.coefficients[k] - t for k, t in zip(rows, truth, strict=True)
        ]
        return Joint(self.blocks).test(gap, rows)

    def sensitivity(self, m: float) -> tuple[float, float]:
        """Widens the interval by the relative-magnitudes bound at `m`.

        Args:
            m: The multiple of the largest pre-period change that the
                post-treatment trend may change by per period.

        Returns:
            The lower and upper limits, each moved outward by
            ``m * max_pre_change * mean_horizon``.

        Raises:
            ValueError: If fewer than two pre-periods exist.
        """
        if self.drift is None:
            raise errors.InputError(
                "sensitivity needs at least two pre-periods"
            )
        bias = m * self.drift * self.horizon
        return self.low - bias, self.high + bias

    def breakdown(self) -> float | None:
        """Finds the smallest `m` at which the widened interval contains zero.

        Returns:
            None when fewer than two pre-periods exist; 0.0 when the
            interval already contains zero; infinity when the bound does
            not grow with `m`; otherwise the distance from zero to the
            nearer interval limit divided by ``max_pre_change *
            mean_horizon``.
        """
        if self.drift is None:
            return None
        gap = min(abs(self.low), abs(self.high))
        if self.low <= 0 <= self.high:
            return 0.0
        scale = self.drift * self.horizon
        return float("inf") if scale == 0 else gap / scale

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "n_never": "untreated",
            "pretrend_p": "pretrend",
            "max_pre_change": "drift",
            "mean_horizon": "horizon",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every field.
        """
        return self.spelling.write(dataclasses.asdict(self))


def widen(
    frame: pandas.DataFrame, unit: str, time: str, outcome: str
) -> pandas.DataFrame:
    """Reshapes a balanced panel to one row per unit and column per period.

    Args:
        frame: Long panel data.
        unit: Unit column.
        time: Period column.
        outcome: Outcome column.

    Returns:
        The outcomes with units as rows and periods as columns, columns in
        increasing period order.

    Raises:
        ValueError: If any unit-period outcome is missing or a unit-period
            pair occurs more than once.
    """
    table = frame.pivot(  # noqa: PD010 -- pivot_table would average repeated unit-period rows; pivot raises on them, as documented
        index=unit, columns=time, values=outcome
    )
    if table.isna().any().any():
        raise errors.InputError(
            "the panel must be balanced with no missing outcomes"
        )
    return table.sort_index(axis=1)


def arms(
    y: numpy.ndarray,
    index: Mapping[Any, int],
    n_periods: int,
    groups: Sequence[Any],
    sizes: Mapping[Any, int],
    members: Mapping[Any, numpy.ndarray],
    never: numpy.ndarray,
    events: Sequence[int],
) -> tuple[dict[int, dict[Any, numpy.ndarray]], dict[int, numpy.ndarray]]:
    """Builds the per-unit outcome changes of each event time.

    Args:
        y: Outcomes, units by periods.
        index: Position of each period.
        n_periods: Number of periods.
        groups: Adoption periods, one per cohort.
        sizes: Number of units of each cohort.
        members: Mask of the units of each cohort.
        never: Mask of the never-treated units.
        events: Event times, in periods from adoption.

    Returns:
        For each event time, the cohort-weighted changes of the treated
        units of each cohort, and the cohort-weighted changes of the
        never-treated units; changes are taken from the period before
        adoption.
    """
    treated_vars: dict[int, dict[Any, numpy.ndarray]] = {}
    control_vars: dict[int, numpy.ndarray] = {}
    for e in events:
        cells = [g for g in groups if 0 <= index[g] + e < n_periods]
        total = sum(sizes[g] for g in cells)
        treated_vars[e] = {}
        control = numpy.zeros(int(never.sum()))
        for g in cells:
            base = index[g] - 1
            delta = y[:, index[g] + e] - y[:, base]
            weight = sizes[g] / total
            treated_vars[e][g] = weight * delta[members[g]]
            control += weight * delta[never]
        control_vars[e] = control
    return treated_vars, control_vars


def aggregate(
    y: numpy.ndarray,
    index: Mapping[Any, int],
    post_cells: Sequence[tuple[Any, int]],
    weights: numpy.ndarray,
    members: Mapping[Any, numpy.ndarray],
    sizes: Mapping[Any, int],
    never: numpy.ndarray,
) -> tuple[float, float]:
    """Aggregates the post-adoption cells into one ATT and its standard error.

    Args:
        y: Outcomes, units by periods.
        index: Position of each period.
        post_cells: Pairs of adoption period and post-adoption period
            position.
        weights: Weight of each cell, summing to one.
        members: Mask of the units of each cohort.
        sizes: Number of units of each cohort.
        never: Mask of the never-treated units.

    Returns:
        The weighted ATT and its standard error.
    """
    n_never = int(never.sum())
    theta_parts = []
    treated_unit: dict[Any, numpy.ndarray] = {}
    control_unit = numpy.zeros(n_never)
    for (g, j), w in zip(post_cells, weights, strict=True):
        delta = y[:, j] - y[:, index[g] - 1]
        treated_unit[g] = treated_unit.get(g, 0.0) + w * delta[members[g]]
        control_unit += w * delta[never]
        theta_parts.append(w * (delta[members[g]].mean() - delta[never].mean()))
    theta = float(sum(theta_parts))
    variance = (
        sum(
            treated_unit[g].var(ddof=1) / sizes[g]
            for g in treated_unit
            if sizes[g] > 1
        )
        + control_unit.var(ddof=1) / n_never
    )
    return theta, float(numpy.sqrt(variance))


def pretest(
    events: Sequence[int],
    coefficients: Sequence[float],
    joint: Joint,
) -> float | None:
    """Tests that the pre-period event-study coefficients are jointly zero.

    Args:
        events: Event times.
        coefficients: The event-study coefficients.
        joint: The independent covariance blocks of the coefficients.

    Returns:
        The small-sample p-value of `Joint.test`, or None when no event
        time is before the reference period or the blocks leave no
        denominator degrees of freedom.
    """
    pre = [k for k, e in enumerate(events) if e < -1]
    if not pre:
        return None
    return joint.test([coefficients[k] for k in pre], pre)


def pretrend(
    events: Sequence[int], coefficients: Sequence[float]
) -> float | None:
    """Finds the largest change between consecutive pre-period coefficients.

    Args:
        events: Event times.
        coefficients: The event-study coefficients.

    Returns:
        The largest absolute change along the pre-period chain that ends at
        the reference period (whose coefficient is 0), or None when there
        is no pre-period besides the reference one.
    """
    pre_events = [e for e in events if e < 0]
    if not [e for e in pre_events if e < -1]:
        return None
    chain = {e: coefficients[events.index(e)] for e in pre_events}
    chain[-1] = 0.0
    ordered = sorted(chain)
    jumps = [abs(chain[b] - chain[a]) for a, b in itertools.pairwise(ordered)]
    return float(max(jumps))


def cohorts(
    frame: pandas.DataFrame,
    wide: pandas.DataFrame,
    unit: str,
    adoption: str,
    index: dict[Any, int],
) -> tuple[pandas.Series, numpy.ndarray, list[Any]]:
    """The adoption period of each unit and the adoption groups.

    Args:
        frame: Long panel data.
        wide: The outcome by unit (rows) and period (columns).
        unit: Unit column.
        adoption: Column with the unit's first treated period.
        index: The position of each period.

    Returns:
        The adoption period of each row of `wide`, whether each is never
        treated, and the adoption groups with a pre-period, sorted.

    Raises:
        ValueError: If the adoption value varies within a unit, there are
            fewer than two never-treated units or no adoption group has a
            pre-period.
    """
    per_unit = frame.groupby(unit)[adoption]
    if (per_unit.nunique(dropna=False) > 1).any():  # noqa: PD101 -- a per-unit count on a SeriesGroupBy, not a check that one Series is constant
        raise errors.InputError("adoption must be constant within a unit")
    adopt = per_unit.first().reindex(wide.index)
    never = adopt.isna().to_numpy()
    if never.sum() < MIN_NEVER_TREATED:
        raise errors.InputError("at least two never-treated units are needed")
    groups = sorted(g for g in adopt.dropna().unique() if g in index)
    groups = [g for g in groups if index[g] >= 1]
    if not groups:
        raise errors.InputError("no adoption group has a pre-period")
    return adopt, never, groups


def study(
    y: numpy.ndarray,
    index: dict[Any, int],
    groups: list[Any],
    cells: tuple[dict[Any, int], dict[Any, numpy.ndarray], numpy.ndarray],
) -> tuple[list[int], list[float], Joint]:
    """The event-study coefficients and their covariance blocks.

    Args:
        y: The outcome by unit and period.
        index: The position of each period.
        groups: The adoption groups.
        cells: The size and member mask of each group, and the
            never-treated mask.

    Returns:
        The event times (all but the reference period `-1`), the mean
        treated change minus the mean never-treated change at each, and
        the independent blocks of their covariance.
    """
    sizes, members, never = cells
    count = y.shape[1]
    events = sorted(
        {
            j - index[g]
            for g in groups
            for j in range(count)
            if j != index[g] - 1
        }
    )
    treated_vars, control_vars = arms(
        y, index, count, groups, sizes, members, never, events
    )
    # Mean treated change minus mean never-treated change at each event time.
    coefficients = [
        float(
            sum(v.mean() for v in treated_vars[e].values())
            - control_vars[e].mean()
        )
        for e in events
    ]
    joint = Joint.build(events, groups, sizes, treated_vars, control_vars)
    return events, coefficients, joint


def estimate(
    frame: pandas.DataFrame,
    unit: str,
    time: str,
    adoption: str,
    outcome: str,
    level: float = 0.95,
) -> Estimate:
    """Estimates group-time ATT against never-treated units, aggregated.

    Args:
        frame: Long panel data.
        unit: Unit column.
        time: Period column.
        adoption: Column with the unit's first treated period (missing for
            never-treated units).
        outcome: Outcome column.
        level: Confidence level.

    Returns:
        The overall ATT with its interval, the event-study coefficients,
        their covariance and the quantities the sensitivity bound uses.

    Raises:
        ValueError: If the panel is unbalanced or repeats a unit-period
            pair, has fewer than three periods, has fewer than two
            never-treated units, the adoption value varies within a unit, or
            no adoption group has a pre-period (groups adopting in the first
            period or in a period not observed are dropped).
    """
    wide = widen(frame, unit, time, outcome)
    periods = list(wide.columns)
    if len(periods) < MIN_PERIODS:
        raise errors.InputError(f"at least {MIN_PERIODS} periods are needed")
    y = wide.to_numpy(dtype=float)
    index = {p: i for i, p in enumerate(periods)}
    adopt, never, groups = cohorts(frame, wide, unit, adoption, index)
    members = {g: (adopt == g).to_numpy() for g in groups}
    sizes = {g: int(members[g].sum()) for g in groups}
    n_never = int(never.sum())
    events, coefficients, joint = study(
        y, index, groups, (sizes, members, never)
    )
    covariance = joint.covariance()
    post_cells = [(g, j) for g in groups for j in range(index[g], len(periods))]
    weights = numpy.array([sizes[cell[0]] for cell in post_cells], dtype=float)
    weights /= weights.sum()
    theta, se = aggregate(y, index, post_cells, weights, members, sizes, never)
    z = float(stats.norm.ppf(0.5 + level / 2))
    pretrend_p = pretest(events, coefficients, joint)
    max_change = pretrend(events, coefficients)
    horizon = float(
        numpy.average(
            [j - index[g] + 1 for g, j in post_cells], weights=weights
        )
    )
    return Estimate(
        estimate=theta,
        se=se,
        low=theta - z * se,
        high=theta + z * se,
        level=level,
        groups={str(g): sizes[g] for g in groups},
        untreated=n_never,
        events=tuple(int(e) for e in events),
        coefficients=tuple(coefficients),
        ses=tuple(
            float(numpy.sqrt(max(covariance[k, k], 0.0)))
            for k in range(len(events))
        ),
        covariance=tuple(tuple(float(v) for v in row) for row in covariance),
        pretrend=pretrend_p,
        drift=max_change,
        horizon=horizon,
        blocks=joint.blocks,
    )
