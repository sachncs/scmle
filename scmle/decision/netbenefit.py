"""Net benefit of a frozen rule with simultaneous intervals.

For a rule that acts on row `i` with `a_i`, an outcome `y_i` and a threshold
probability `t` with weight `w = t / (1 - t)`,

    NB(t) = mean(a y) - w mean(a (1 - y)).

The baselines are treat none (`NB = 0`), treat all
(`NB = P - (1 - P) w`) and, when a column of past decisions `b_i` is given,
the incumbent. Each difference `D_b(t) = NB_rule(t) - NB_b(t)` is a ratio of
row means, so a cluster bootstrap resamples whole clusters (or single rows
when there are none). The band is simultaneous over the baselines and a grid
of `t` in the chartered range: the critical value `c` is the `1 - alpha`
quantile of `max_{b, t} (D*_b(t) - D_b(t)) / sd_b(t)` over the bootstrap
replicates, and the lower bound is `D_b(t) - c sd_b(t)`. The claim `useful`
needs the lower bound above zero everywhere on the grid. The coverage of the
band is a statement about the frozen rule on the population of the table; its
finite-sample coverage is measured by the certificates and is asymptotic in
the number of clusters.
"""

import dataclasses
import hashlib
from typing import Any
from typing import ClassVar

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from scmle.assurance.framing import costs
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.runtime import randomness

GRID_POINTS = 21
MIN_SD = 1e-12
USEFUL = "useful"
NOT_USEFUL = "not_useful_in_range"
BASELINE_NAMES = ("treat_none", "treat_all", "incumbent")


class RepeatError(RuntimeError):
    """A frozen rule was evaluated on the final table a second time."""


def digest(label: str, threshold: float) -> str:
    """SHA-256 of a frozen rule's label and threshold.

    The rule is identified by what fixed it on development data, never by
    its actions on the final table. A threshold that is not a finite real
    number (a bool counts as not) is rejected with a `ValueError` by
    `qualification.Field.finite`.

    Args:
        label: Text identifying how the rule was fixed.
        threshold: The rule's threshold.

    Returns:
        The hexadecimal SHA-256 digest of the label and the `repr` of the
        threshold as a float, joined by `|`.
    """
    payload = (
        f"{label}|{qualification.Field(name='threshold').finite(threshold)!r}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def columns(
    y: NDArray[numpy.float64],
    acts: NDArray[numpy.float64],
    incumbent: NDArray[numpy.float64] | None,
) -> NDArray[numpy.float64]:
    """Row statistics `[a y, a (1-y), y, 1-y, b y, b (1-y)]`.

    Args:
        y: Outcomes, 0 or 1.
        acts: The rule's actions `a`, aligned with `y`.
        incumbent: The incumbent's decisions `b`, or None, in which case
            the incumbent is taken to never act.

    Returns:
        An array with one row per observation and the six statistics as
        columns.
    """
    base = incumbent if incumbent is not None else numpy.zeros_like(y)
    return numpy.column_stack(
        [acts * y, acts * (1 - y), y, 1 - y, base * y, base * (1 - y)]
    )


def diffs(
    means: NDArray[numpy.float64],
    weights: NDArray[numpy.float64],
    with_incumbent: bool,
) -> NDArray[numpy.float64]:
    """Differences against each baseline; shape `(R, baselines, grid)`.

    Args:
        means: Row-mean statistics, shape `(R, 6)`.
        weights: The odds `t / (1 - t)` on the grid.
        with_incumbent: Whether the incumbent is a baseline.

    Returns:
        The differences of the rule from treat none, treat all and, when
        `with_incumbent`, the incumbent, in that order; for the treat-none
        baseline this is the rule's own net benefit.
    """
    rule = means[:, [0]] - means[:, [1]] * weights
    everyone = means[:, [2]] - means[:, [3]] * weights
    rows = [rule, rule - everyone]
    if with_incumbent:
        rows.append(rule - (means[:, [4]] - means[:, [5]] * weights))
    return numpy.stack(rows, axis=1)


def redraw(
    stats: NDArray[numpy.float64],
    groups: NDArray[numpy.intp] | None,
    replicates: int,
    rng: numpy.random.Generator,
) -> NDArray[numpy.float64]:
    """Bootstrap row means, resampling clusters or rows; shape `(B, 6)`.

    Args:
        stats: Row statistics, shape `(rows, 6)`.
        groups: Cluster index per row, or None to resample rows.
        replicates: Number of bootstrap replicates `B`.
        rng: Random generator drawing the resampling counts.

    Returns:
        The mean of each statistic in each replicate, shape `(B, 6)`.
    """
    n = stats.shape[0]
    if groups is None:
        types, inverse, counts = numpy.unique(
            stats, axis=0, return_inverse=True, return_counts=True
        )
        del inverse
        draws = rng.multinomial(n, counts / n, size=replicates)
        sums = draws @ types
        result: NDArray[numpy.float64] = sums / n
        return result
    size = int(numpy.max(groups)) + 1
    sums_by = numpy.zeros((size, stats.shape[1]))
    numpy.add.at(sums_by, groups, stats)
    rows_by = numpy.bincount(groups, minlength=size).astype(float)
    draws = rng.multinomial(size, numpy.full(size, 1.0 / size), size=replicates)
    totals: NDArray[numpy.float64] = (draws @ sums_by) / (draws @ rows_by)[
        :, None
    ]
    return totals


def factorize(clusters: ArrayLike | None) -> NDArray[numpy.intp] | None:
    """Cluster labels as integers `0 .. G-1`, or None.

    Args:
        clusters: Cluster label per row, or None.

    Returns:
        The integer code of each row's cluster, or None when `clusters` is
        None.

    Raises:
        ValueError: If `clusters` is not one-dimensional.
    """
    if clusters is None:
        return None
    labels = numpy.asarray(clusters)
    if labels.ndim != 1:
        raise errors.InputError("clusters must be one-dimensional")
    return numpy.unique(labels, return_inverse=True)[1].astype(numpy.intp)


@dataclasses.dataclass(frozen=True, slots=True)
class Benefit:
    """Net benefit of a frozen rule over a range of threshold probabilities.

    Attributes:
        thresholds: The grid of `t`.
        rule: Net benefit of the rule on the grid.
        everyone: Net benefit of acting on every row.
        incumbent: Net benefit of the incumbent, or None.
        baselines: Names of the baselines compared, in order.
        difference: Point differences, shape `(baselines, grid)`.
        lower: Simultaneous lower bounds, same shape.
        critical: The bootstrap critical value `c`.
        alpha: One-sided level of the band.
        replicates: Bootstrap replicates.
        rows: Rows in the table.
        clusters: Clusters (equal to `rows` when rows are independent).
        claim: `useful` or `not_useful_in_range`.
        useful: First and last grid value of the longest run of
            consecutive grid points at which the lower bound is positive
            against every baseline (the earliest run if several tie), or
            None if there is no such point.
    """

    thresholds: tuple[float, ...]
    rule: tuple[float, ...]
    everyone: tuple[float, ...]
    incumbent: tuple[float, ...] | None
    baselines: tuple[str, ...]
    difference: tuple[tuple[float, ...], ...]
    lower: tuple[tuple[float, ...], ...]
    critical: float
    alpha: float
    replicates: int
    rows: int
    clusters: int
    claim: str
    useful: tuple[float, float] | None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "treat_all": "everyone",
            "useful_range": "useful",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            Every field of the report as a mapping.
        """
        return self.spelling.write(dataclasses.asdict(self))


def stretch(
    grid: NDArray[numpy.float64], positive: NDArray[numpy.bool_]
) -> tuple[float, float] | None:
    """The longest run of grid points where every lower bound is positive.

    Args:
        grid: The grid of thresholds, in order.
        positive: Whether the bound is positive at each grid point.

    Returns:
        The first and last grid value of the longest run (the earliest if
        several are as long), or None if no point is positive.
    """
    best: tuple[int, int] | None = None
    start: int | None = None
    for index in range(len(grid) + 1):
        good = index < len(grid) and bool(positive[index])
        if good and start is None:
            start = index
        if not good and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    if best is None:
        return None
    return float(grid[best[0]]), float(grid[best[1] - 1])


def band(
    stats: NDArray[numpy.float64],
    groups: NDArray[numpy.intp] | None,
    weights: NDArray[numpy.float64],
    incumbent: bool,
    settings: tuple[float, int, int],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], float]:
    """The net-benefit differences and their simultaneous lower band.

    The band is studentized: each grid point's bootstrap standard error
    (at least `MIN_SD`) scales one critical value, the `1 - alpha` quantile
    of the largest standardized deviation over the grid and baselines.

    Args:
        stats: `columns`'s per-row statistics.
        groups: Cluster index per row, or None for independent rows.
        weights: The odds `t / (1 - t)` of each grid threshold.
        incumbent: Whether the statistics carry the incumbent's columns.
        settings: The one-sided level `alpha`, the bootstrap replicates and
            the seed of the bootstrap stream.

    Returns:
        The differences against each baseline at each grid point, their
        lower band and the critical value.
    """
    alpha, replicates, seed = settings
    rng = randomness.Stream(
        seed=seed, component="decision.netbenefit", index=0
    ).spawn()
    point = diffs(stats.mean(axis=0, keepdims=True), weights, incumbent)[0]
    boot = diffs(redraw(stats, groups, replicates, rng), weights, incumbent)
    sd = numpy.maximum(boot.std(axis=0, ddof=1), MIN_SD)
    sup = ((boot - point) / sd).reshape(replicates, -1).max(axis=1)
    critical = float(numpy.quantile(sup, 1.0 - alpha))
    return point, point - critical * sd, critical


def curve(
    means: NDArray[numpy.float64], start: int, weights: NDArray[numpy.float64]
) -> tuple[float, ...]:
    """Net benefit of one policy at each grid threshold.

    Args:
        means: The mean of each of `columns`'s statistics.
        start: The column of the policy's true positives; its false
            positives are the next column.
        weights: The odds `t / (1 - t)` of each grid threshold.

    Returns:
        True positives minus odds-weighted false positives, per row, at each
        grid threshold.
    """
    return tuple(float(v) for v in means[start] - means[start + 1] * weights)


def lowerband(
    y: ArrayLike,
    acts: ArrayLike,
    t_range: tuple[float, float],
    *,
    incumbent: ArrayLike | None = None,
    clusters: ArrayLike | None = None,
    alpha: float = 0.05,
    replicates: int = 500,
    seed: int = 0,
    points: int = GRID_POINTS,
) -> Benefit:
    """Net benefit of a frozen rule with a simultaneous lower band.

    Args:
        y: Outcomes, 0 or 1.
        acts: The frozen rule's actions on these rows, 0 or 1.
        t_range: Chartered range `(t_lo, t_hi)` of threshold probabilities.
        incumbent: The incumbent's past decisions, or None.
        clusters: Cluster label per row, or None for independent rows.
        alpha: One-sided level of the band.
        replicates: Bootstrap replicates (the charter's `permutations_b`).
        seed: Seed of the bootstrap stream.
        points: Grid points on the range; ignored (one point) when the
            range is a single value.

    Returns:
        The report, including the claim `useful` or `not_useful_in_range`.

    Raises:
        ValueError: If `incumbent` or `clusters` does not have the length of
            `y`, `t_range` does not satisfy `0 < t_lo <= t_hi < 1`, or
            `alpha` is not strictly between 0 and 1. Invalid outcomes,
            actions, incumbent or `replicates` below 20 are also rejected
            with a `ValueError` by `costs.Outcomes.pair`,
            `costs.Outcomes.dichotomous`, `qualification.Field.count` and
            `factorize`.
    """
    outcomes, actions = costs.Outcomes(y).pair(acts)
    base = (
        None
        if incumbent is None
        else costs.Outcomes.dichotomous(incumbent, "b")
    )
    if base is not None and base.shape != outcomes.shape:
        raise errors.InputError("incumbent must have the length of y")
    low, high = t_range
    if not 0.0 < low <= high < 1.0:
        raise errors.InputError("t_range must satisfy 0 < t_lo <= t_hi < 1")
    if not 0.0 < alpha < 1.0:
        raise errors.InputError("alpha must be strictly between 0 and 1")
    qualification.Field(name="replicates").count(replicates, minimum=20)
    grid = numpy.linspace(low, high, 1 if low == high else points)
    weights = grid / (1.0 - grid)
    stats = columns(outcomes, actions, base)
    groups = factorize(clusters)
    if groups is not None and groups.shape != outcomes.shape:
        raise errors.InputError("clusters must have the length of y")
    point, lower, critical = band(
        stats, groups, weights, base is not None, (alpha, replicates, seed)
    )
    positive = numpy.all(lower > 0.0, axis=0)
    mean_row = stats.mean(axis=0)
    names = BASELINE_NAMES if base is not None else BASELINE_NAMES[:2]
    n_clusters = (
        int(numpy.max(groups)) + 1 if groups is not None else len(outcomes)
    )
    claim = USEFUL if bool(positive.all()) else NOT_USEFUL
    return Benefit(
        thresholds=tuple(float(t) for t in grid),
        rule=curve(mean_row, 0, weights),
        everyone=curve(mean_row, 2, weights),
        incumbent=None if base is None else curve(mean_row, 4, weights),
        baselines=names,
        difference=tuple(tuple(float(v) for v in row) for row in point),
        lower=tuple(tuple(float(v) for v in row) for row in lower),
        critical=critical,
        alpha=alpha,
        replicates=replicates,
        rows=len(outcomes),
        clusters=n_clusters,
        claim=claim,
        useful=stretch(grid, positive),
    )


class Examiner:
    """Evaluates one frozen rule on the final table exactly once.

    The rule is registered by its hash before the final table is read; the
    second call raises, so the interval is valid for the frozen rule and one
    look. The table counts as evaluated once the hash check passes, even if
    the band then rejects its input.

    Attributes:
        frozen: The registered hash of the frozen rule.
        used: Whether the final table has already been evaluated.
    """

    def __init__(self, frozen: str) -> None:
        """Registers the hash of the frozen rule.

        Args:
            frozen: Hash of the frozen rule. A blank or non-string value is
                rejected with a `ValueError`.
        """
        candidate: object = frozen  # callers may pass a non-string
        if not isinstance(candidate, str) or not candidate.strip():
            raise errors.InputError("the rule hash must be a non-blank string")
        self.frozen = frozen
        self.used = False

    def evaluate(
        self,
        frozen: str,
        y: ArrayLike,
        acts: ArrayLike,
        t_range: tuple[float, float],
        **options: Any,
    ) -> Benefit:
        """Runs the band once; a changed rule or a second call is refused.

        Args:
            frozen: Hash of the rule being evaluated; must equal the
                registered hash.
            y: Outcomes on the final table, 0 or 1.
            acts: The frozen rule's actions on the final table.
            t_range: Chartered range of threshold probabilities.
            **options: Further keyword arguments of `lowerband`.

        Returns:
            The net benefit report of the one permitted evaluation.

        Raises:
            RepeatError: If `frozen` differs from the registered
                hash, or the final table was already evaluated.
        """
        if frozen != self.frozen:
            raise RepeatError(
                "the rule differs from the one registered before the final "
                "table was read"
            )
        if self.used:
            raise RepeatError(
                "the final table was already evaluated for this rule"
            )
        self.used = True
        return lowerband(y, acts, t_range, **options)
