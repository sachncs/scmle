"""Dataset profiling: task resolution, feature typing, findings.

Profiling never fits model state. Risk findings are hypotheses, not verdicts:
a feature strongly associated with the target may be a good predictor or a
leak, and statistics alone cannot tell which. Leakage suspicion comes from
`scmle.assurance.admissibility.screen`, a permutation test with multiplicity
control, not from a fixed cutoff.
"""

from collections.abc import Mapping
import dataclasses
import math
from typing import Any

import pandas
import threadpoolctl

from scmle.assurance.admissibility import screen
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data.profiling import label_noise
from scmle.data.profiling import missingness
from scmle.data.validation import columns
from scmle.pipeline import fingerprint
from scmle.pipeline import inspection
import scmle.runtime.budget

SEVERE_IMBALANCE = 10.0
# Most math-library (OpenMP, BLAS) threads preparation runs under; the
# run's `resources.cpu` lowers it further, never raises it. Every cost model
# that prices preparation (`rest` below, `label_noise.cost`,
# `fingerprint.cost`, `screen.bound`) was fitted at OMP_NUM_THREADS=1, yet a
# run without `cpu` profiled under every core: madelon and philippine
# (C14) took 11.7 s and 16.1 s of a 30 s budget. Remeasured 2026-12-04
# (`label_noise.contradict`, the costliest step, five repeats each, median
# seconds at 1 / 2 / 4 / 12 threads, laptop of 12 cores at load average
# 24-67): 572 x 500 4.2 / 11.8 / 10.8 / 7.8; 929 x 308 2.3 / 1.9 / 3.2 /
# 13.6; 4,000 x 30 0.57 / 4.7 / 9.6 / -. One thread was fastest or within
# the spread of the fastest on every shape: at the at most
# `label_noise.MAX_ROWS` rows
# preparation fits, the boosted model's per-feature binning dispatch and
# the threads' contention cost more than they parallelize. Results do not
# depend on the cap (the histogram sums run per feature, in order; checked
# byte-identical by `tests/unit/test_prepare_threads.py`).
THREADS = 1


def cap(cpu: int | None) -> int:
    """Returns the math-library threads preparation may use.

    Args:
        cpu: The run's `resources.cpu`, or None when unset.

    Returns:
        `THREADS`, lowered to `cpu` when that is smaller.
    """
    return THREADS if cpu is None else min(cpu, THREADS)


def summarize(
    target: pandas.Series, task: tasks.Task
) -> tuple[dict[str, Any], list[str]]:
    """Summarizes the target distribution and imbalance risk.

    Args:
        target: The target column.
        task: Resolved task type.

    Returns:
        A pair of the summary dict and the risk sentences. For
        classification the summary holds class counts and the imbalance
        ratio (largest to smallest class) and the risks include a warning
        when the ratio reaches `SEVERE_IMBALANCE`. Otherwise the summary
        holds mean, std and skew, and the risks are empty.
    """
    if not task.classification:
        moments = target.astype(float).agg(["mean", "std", "skew"])
        stats = {str(k): float(v) for k, v in moments.to_dict().items()}
        return {"task": task.value, **stats}, []
    counts = target.value_counts()
    ratio = float(counts.iloc[0] / counts.iloc[-1])
    summary = {
        "task": task.value,
        "n_classes": len(counts),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "imbalance_ratio": ratio,
    }
    risks = []
    if ratio >= SEVERE_IMBALANCE:
        risks.append(f"severe class imbalance (ratio {ratio:.1f}:1)")
    return summary, risks


# Preparation outside the leakage screen, the baselines and the label-noise
# check (split, ingest, statistics, the per-column target association of
# `describe`, missingness, custody): seconds = REST_BASE + REST_ROW x rows +
# REST_COLUMN x columns + REST_CELL x rows x columns. The column term is
# `describe`'s small tree per column, which a short, very wide table pays
# whatever its rows (arcene, 100 x 10,000: 44 s). Admission gates a
# wall-clock budget (`limits.Governor` reads time.monotonic), so the model
# is fitted to wall seconds, not CPU seconds. Fitted 2026-12-02 on 35 real
# tables of C14: the 30 of custody's `development` split and the five wide
# ones of its `validation` split that the old fit missed or over-priced
# (Bioresponse, gina, fabert, isolet, Internet-Advertisements; 100-4,000
# rows, 6-10,000 columns), as wall seconds from `Project(...)` to the
# training stage less those three parts (each timed by wrapping it), at a
# 120 s budget, OMP_NUM_THREADS=1, four runs at a time as C14 runs them
# (`refusal.PARALLEL`), on a laptop at load average 90-110
# (`tests/unit/test_refusal.py` holds the measurements): least squares on
# the relative error gives 1.28, 7.60e-5, 3.44e-3 and 4.54e-7, stated to
# two figures. The estimate is given no column types, so one model prices
# a numeric table (Bioresponse, 8.0 s measured) and a text-typed one of
# fewer cells (Internet-Advertisements, 12.0 s) alike. A non-numeric-cell
# term (Internet-Advertisements is the only wide table with such columns),
# a class term or a columns-squared term did not tighten the bound out of
# sample (leave-one-out misses 3-4 of 35, as this form's 3), so the plain
# form stays (`tests/unit/test_refusal.py` records the comparison).
REST_BASE = 1.3
REST_ROW = 7.6e-5
REST_COLUMN = 3.4e-3
REST_CELL = 4.5e-7
# The margin is the one-sided 1 - REST_ALPHA upper prediction bound of a
# new table's measured-to-fitted ratio: exp(m + t(1 - REST_ALPHA, n - 1) x
# s x sqrt(1 + 1/n)) over the n = 35 log ratios (m = 0.051, s = 0.19),
# 1.46. Two tables (isolet 1.57, har 1.52) lie above it, within the
# ceil(0.05 x 35) = 2 a 95 % bound allows.
REST_ALPHA = 0.05
REST_MARGIN = 1.46
# Inspection drops constant, identifier and empty columns, so the leakage
# screen and the baselines see fewer columns than the table has. The least
# share they kept on the 35 tables above was 147 of 180 (volkert, 0.817);
# a new table falls below the least of n = 35 with probability at most
# 1 / (n + 1) = 0.028 (an order statistic, whatever the distribution), so
# KEPT = 0.81 is a lower bound on the share kept at more than 1 - REST_ALPHA.
KEPT = 0.81
# A screen declining before proposing still reads every column once
# (`planning.foresee`): arcene (80 rows, 9,897 columns) took 1.53 s. Wall
# seconds of `screen.vet` at a 30 s budget, 2026-12-04, OMP_NUM_THREADS=1,
# one at a time, load average 4-8, at the screen's most rows (2,000):
# 4,000 and 8,000 columns all reading a binary target 0.98 and 1.87 s;
# 4,000 of 26 classes 2.79 s; 4,000 noise, gap or text 0.97-1.08 s; 10,000
# on 100 rows 1.47 s. The binary line is 0.08 s + 2.24e-4 s a column, and a
# class adds 1.88e-5 s a column: a quarter more, to two figures, is
# DECLINE_SECONDS (class term out) and DECLINE_CLASS_SECONDS, fixed part
# `SCAN_SECONDS`, over every decline measured (arcene 1.53 s against 3.76,
# Bioresponse 0.47/1.49, isolet 0.31/1.53, har 0.26/1.21, each synthetic
# one). Regression, not measured, bounds no column (`planning.bounded`).
DECLINE_SECONDS = 2.3e-4
DECLINE_CLASS_SECONDS = 2.4e-5
# `spare` and `budget.Reserve.minimum` sum the same parts in other orders;
# under 16 terms each off by a unit roundoff (2^-53) of a sum under 1e7 s is
# 1.8e-8 s, so a microsecond keeps a squeezed run inside its budget.
SLACK = 1e-6


def rest(rows: int, columns: int = 0) -> float:
    """Predicts an upper bound on the seconds of the uncapped profiling.

    Args:
        rows: Rows profiled.
        columns: Feature columns.

    Returns:
        `REST_MARGIN x (REST_BASE + REST_ROW x rows + REST_COLUMN x columns
        + REST_CELL x rows x columns)`.
    """
    return REST_MARGIN * (
        REST_BASE
        + REST_ROW * rows
        + REST_COLUMN * columns
        + REST_CELL * rows * columns
    )


def sift(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts the seconds of the leakage screen as it will run.

    The screen declines a scan before proposing anything when its shape
    predicts more than its limit (`planning.foresee`), which is at least
    `screen.undercut` of the columns it gets; when even that of `KEPT` of
    them is over the share, it surely declines, at the price of the reading
    that predicted it (`dismiss`).

    Otherwise the screen may run; its own predictions (`foresee`, `reckon`,
    then the probe) decline any work over its limit. It is allotted the
    smaller of its share (or `screen.bound`) and what the rest of the
    minimum run spares (`spare`), never under its least scan (that bound or
    `dismiss`): such a table is priced at the share, so refused, not squeezed
    to a sure decline. The run gives the screen this allotment (`allot`).

    Args:
        rows: Development rows.
        columns: Feature columns.
        classes: Classes of the target; below two means regression.
        budget: The run's time budget in seconds.

    Returns:
        `dismiss` for a sure decline (`declines`); else `spare`, held
        between the least scan and the smaller of `screen.bound` and the
        share, or that smaller when `spare` is under the least scan.
    """
    gone = dismiss(columns, classes)
    if declines(columns, budget):
        return gone
    least = max(screen.undercut(math.ceil(KEPT * columns)), gone)
    limit = budget * screen.SCREEN_SHARE
    full = max(min(screen.bound(rows, columns, classes), limit), gone)
    room = spare(rows, columns, classes, budget)
    if room < least:
        return full
    return min(full, room)


def declines(columns: int, budget: float) -> bool:
    """Whether the leakage screen surely declines before proposing.

    Args:
        columns: Feature columns.
        budget: The run's time budget in seconds.

    Returns:
        Whether even `screen.undercut` of `KEPT` of them is over its share.
    """
    least = screen.undercut(math.ceil(KEPT * columns))
    return least > budget * screen.SCREEN_SHARE


def dismiss(columns: int, classes: int) -> float:
    """Bounds the seconds of a screen that declines before proposing.

    Args:
        columns: Feature columns.
        classes: Classes of the target; 0 for regression.

    Returns:
        `screen.SCAN_SECONDS` plus, a column, `DECLINE_SECONDS` and
        `DECLINE_CLASS_SECONDS` a class.
    """
    rate = DECLINE_SECONDS + DECLINE_CLASS_SECONDS * classes
    return screen.SCAN_SECONDS + rate * columns


def spare(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts the seconds the minimum run leaves the leakage screen.

    The minimum run (`budget.Reserve.minimum`) is the first honest trial
    (`budget.cheapest`), the reserve's floor (`budget.floor`) and
    preparation: besides the screen, `rest`, `gauge` and `noise`.

    Args:
        rows: Development rows.
        columns: Feature columns.
        classes: Classes of the target; below two means regression.
        budget: The run's time budget in seconds.

    Returns:
        The budget less all of that and `SLACK`; negative: it cannot fit.
    """
    taken = rest(rows, columns) + gauge(rows, columns, classes, budget)
    if classes >= inspection.MIN_BALANCE_CLASSES:
        taken += noise(rows, columns, classes, budget)
    floor = scmle.runtime.budget.floor(rows, columns, classes, budget)
    taken += scmle.runtime.budget.cheapest(rows, columns) + sum(floor.values())
    return budget - taken - SLACK


def gauge(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts the seconds of the difficulty baselines as they will run.

    `fingerprint.gauge` skips, before reading a row, when its allowance
    (`fingerprint.SHARE` of the budget) does not afford
    `fingerprint.MIN_DIFFICULTY_ROWS` rows of the plan's features. Fewer
    features afford more rows, so the skip is certain only when it holds
    at the least share of the columns a plan keeps (`KEPT`).

    Args:
        rows: Development rows.
        columns: Feature columns.
        classes: Classes of the target; below two means regression.
        budget: The run's time budget in seconds.

    Returns:
        0.0 for a sure skip, else the smaller of `fingerprint.cost` and the
        allowance.
    """
    allowance = budget * fingerprint.SHARE
    ways = classes if classes >= inspection.MIN_BALANCE_CLASSES else 1
    afforded = fingerprint.affordable(
        math.ceil(KEPT * columns), ways, allowance
    )
    if afforded < min(fingerprint.MIN_DIFFICULTY_ROWS, rows):
        return 0.0
    return min(fingerprint.cost(rows, columns, classes), allowance)


def noise(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts the seconds of the label-noise check as it will run.

    The check samples the rows, and on a table too wide for
    `label_noise.MIN_ROWS` rows of every column the columns, that its
    allowance (`label_noise.SHARE` of the budget) admits
    (`label_noise.plan`), and skips when one column does not fit; those
    rows and columns are priced by `label_noise.cost`, the single cost
    model the admission and this estimate share.

    Args:
        rows: Development rows.
        columns: Feature columns.
        classes: Classes of the target.
        budget: The run's time budget in seconds.

    Returns:
        `label_noise.cost` of the rows and columns checked, or 0.0 when the
        check will be skipped.
    """
    limit, width = label_noise.plan(
        columns, classes, budget * label_noise.SHARE
    )
    if width == 0:
        return 0.0
    return label_noise.cost(min(rows, limit), width, classes)


def estimate(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts an upper bound on the seconds of data preparation.

    Preparation is reading and profiling the development rows: the leakage
    screen and its probe, the difficulty baselines and, for classification,
    the label-noise check. Each of those three is priced as it will run:
    the screen at the reading that predicts a sure decline, else at the
    allotment the run gives it, at most its share and what the minimum run
    spares (`sift`); the baselines at nothing when they surely skip, else
    at most their share (`gauge`); the label-noise check on the rows its
    allowance admits (`noise`). The rest, which grows with rows x columns,
    is `rest`.

    Args:
        rows: Development rows to be profiled.
        columns: Feature columns.
        classes: Classes of the target; below two means regression.
        budget: The run's time budget in seconds.

    Returns:
        The predicted seconds.

    Raises:
        InputError: If a count is negative or the budget is not positive.
    """
    if min(rows, columns, classes) < 0 or budget <= 0:
        raise errors.InputError(
            "estimate needs non-negative rows, columns and classes and a "
            f"positive budget, got {rows}, {columns}, {classes}, {budget}"
        )
    total = rest(rows, columns) + sift(rows, columns, classes, budget)
    total += gauge(rows, columns, classes, budget)
    if classes >= inspection.MIN_BALANCE_CLASSES:
        total += noise(rows, columns, classes, budget)
    return total


def withhold(top: Mapping[str, int]) -> tuple[dict[str, int], int]:
    """Drops from one column's `top` the levels too rare to publish.

    The statistics are written to `dataset_profile.json`. A level shared by
    fewer than `artifacts.FLOOR` rows (k-anonymity at k = 5) can single out
    the rows that hold it, such as a name or an identifier, so it is
    withheld.

    Args:
        top: The column's listed levels and their row counts.

    Returns:
        The levels kept and how many were withheld.
    """
    kept = {k: n for k, n in top.items() if n >= artifacts.FLOOR}
    return kept, len(top) - len(kept)


def allot(
    spec: tasks.Config,
    frame: pandas.DataFrame,
    task: tasks.Task,
    total: int | None,
) -> float | None:
    """Returns the seconds the leakage screen may take, when under its share.

    Admission priced the screen at `sift` of the shape the reservation
    stage saw (`cost.dimensions`: labelled rows, every column but the
    targets, the classes); the screen gets no more, or preparation could
    outrun the estimate the run was admitted on. `spare` does not grow
    with rows above `fingerprint.MIN_DIFFICULTY_ROWS` (below it the
    baselines' skip can lift it), so it is read at the whole data's rows
    (`total`, never fewer than were labelled): at most the admitted price,
    which a screen squeezed below its least scan keeps by declining.

    Args:
        spec: The run's specification.
        frame: The development rows, with the target.
        task: Resolved task type.
        total: Rows in the whole dataset, or None when `frame` is all.

    Returns:
        `spare`, at least zero, when it is under the screen's share and
        `screen.bound`; None when the screen keeps its share or surely
        declines whatever it is given.
    """
    data = spec.data
    named = {data.target, *data.targets}
    columns = sum(1 for column in frame.columns if column not in named)
    rows = max(total or 0, len(frame))
    classes = int(frame[data.target].nunique()) if task.classification else 0
    budget = spec.resources.budget
    room = spare(rows, columns, classes, budget)
    limit = budget * screen.SCREEN_SHARE
    full = min(screen.bound(rows, columns, classes), limit)
    if declines(columns, budget) or room >= full:
        return None
    return max(room, 0.0)


def sieve(
    inspector: inspection.Inspection,
    frame: pandas.DataFrame,
    names: list[str],
    task: tasks.Task,
    total: int | None,
    counted: pandas.DataFrame | None = None,
) -> screen.Screen | None:
    """Screens the development rows within the screen's allotment (`allot`).

    `screen.vet` takes its limit as `SCREEN_SHARE` of the budget it gets,
    so it gets the budget whose share is the allotment; a declined report
    names the run's own budget and the allotment.

    Args:
        inspector: The profiler, whose `screen` runs at the full share.
        frame: The development rows.
        names: Feature columns to screen.
        task: Resolved task type.
        total: Rows in the whole dataset, or None when `frame` is all.
        counted: Every row the split saw, which the duplication test
            counts (`screen.vet`); None counts `frame`.

    Returns:
        The screen report, or None when no screen applies
        (`Inspection.screen`).
    """
    spec = inspector.spec
    limit = allot(spec, frame, task, total)
    data = spec.data
    numeric = pandas.api.types.is_numeric_dtype(frame[data.target])
    if limit is None or not (task.classification or numeric):
        return inspector.screen(frame, names, task, counted)
    report = screen.vet(
        frame,
        data.target,
        "classification" if task.classification else "regression",
        names,
        spec.validation.seed,
        data.group,
        data.time,
        time_budget_seconds=limit / screen.SCREEN_SHARE,
        cutoff=data.cutoff,
        known=data.known,
        counted=counted,
    )
    if not report.rationale.startswith("work limit"):
        return report
    rationale = f"work limit of {limit:.1f} s, what the minimum run of a "
    rationale += f"{spec.resources.budget:g} s time budget leaves the screen"
    return dataclasses.replace(report, rationale=rationale)


class Profiler(inspection.Inspection):
    """Builds a `Portrait` for a dataset under a project spec.

    The column checks are `inspection.Inspection`'s; the assembly of the
    portrait, its feature plan and the monotonic constraints are here.
    """

    def __init__(self, spec: tasks.Config, texts: tuple[str, ...] = ()) -> None:
        """Initializes the profiler.

        Args:
            spec: Project specification describing column roles.
            texts: Columns a data kind declares free text: they are
                profiled as text however few rows there are, so a short
                corpus keeps its text instead of dropping it as an id.
        """
        self.spec = spec
        self.texts = texts

    @staticmethod
    def point(rows: int, columns: int, classes: int, budget: float) -> float:
        """Predicts the central seconds of data preparation, not a bound.

        `estimate` stacks two conservative prices: `rest` is its fit times
        `REST_MARGIN`, a 95 % upper prediction bound, and a leakage screen
        the minimum run cannot spare its least scan is priced at its whole
        share (`sift`). Here `rest` is the least-squares fit itself,
        `rest / REST_MARGIN`, a central estimate: the 35 tables' log
        measured-to-fitted ratios average m = 0.051 (`REST_MARGIN`), a
        geometric-mean ratio of exp(m) = 1.05, and Bioresponse measured
        8.0 s against a fit of 10.6 s. The screen is its least scan
        (`dismiss` for a sure decline), at most what `sift` charges; the
        baselines and the label-noise check keep their prices (`gauge`,
        `noise`). So this never exceeds `estimate`.
        The run is refused up front only when even this does not fit
        (`budget.Reserve.admit`'s `central`); measured preparation decides
        the rest.

        Args:
            rows: Development rows to be profiled.
            columns: Feature columns.
            classes: Classes of the target; below two means regression.
            budget: The run's time budget in seconds.

        Returns:
            The predicted seconds.

        Raises:
            InputError: As `estimate` does.
        """
        upper = estimate(rows, columns, classes, budget)
        gone = dismiss(columns, classes)
        least = max(screen.undercut(math.ceil(KEPT * columns)), gone)
        priced = sift(rows, columns, classes, budget)
        sifted = gone if declines(columns, budget) else min(priced, least)
        central = rest(rows, columns) / REST_MARGIN + sifted
        return min(upper - rest(rows, columns) - priced + central, upper)

    def constrain(self, numeric: list[str]) -> dict[str, int]:
        """Validates the monotonic constraints against the numeric features.

        Args:
            numeric: Names of the numeric feature columns.

        Returns:
            The monotonic constraints from the project specification, as a
            dict from column name to direction.

        Raises:
            BlockedError: If a constrained column is not a numeric feature.
        """
        wanted = self.spec.data.monotonic
        unusable = sorted(set(wanted) - set(numeric))
        if unusable:
            raise errors.BlockedError(
                f"monotonic constraints need numeric feature columns: "
                f"{unusable} are missing, excluded or not numeric"
            )
        return dict(wanted)

    def describe(
        self,
        frame: pandas.DataFrame,
        statistics: dict[str, dict[str, Any]],
        features: Mapping[str, list[str]],
        task: tasks.Task,
    ) -> None:
        """Withholds rare levels and records each feature's association.

        Each column's `top` keeps only the levels `withhold` publishes; a
        column that lost some records how many under `withheld`.

        These two numbers feed the dataset fingerprint only. They carry no
        cutoff and raise no finding; leakage suspicion comes from
        `Inspection.screen`. Each column is read as the kind `inspect` typed
        it, so its kind is not detected a second time (on a table of 1,556
        text-typed columns, Internet-Advertisements, the second detection
        was a quarter of preparation).

        Args:
            frame: The dataset.
            statistics: Per-column statistics; updated in place with
                `target_association` and `missingness_association`, and
                with `top` and `withheld` for columns that list levels.
            features: Feature columns by kind name, as `inspect` returns
                them; the `numeric` and `categorical` ones are described.
            task: Resolved task type.
        """
        for described in statistics.values():
            if described.get("top") is None:
                continue
            kept, count = withhold(described["top"])
            described["top"] = kept
            if count > 0:
                described["withheld"] = count
        target = frame[self.spec.data.target]
        kinds = {kind.name: kind for kind in columns.KINDS}
        for family in ("numeric", "categorical"):
            kind = kinds[family]
            for name in features[family]:
                series = frame[name]
                statistics[name]["target_association"] = round(
                    kind.association(series, target, task), 4
                )
                statistics[name]["missingness_association"] = round(
                    kind.discriminate(series, target, task), 4
                )

    def profile(
        self,
        frame: pandas.DataFrame,
        manifest: scmle.contracts.data.Manifest,
        task: tasks.Task,
        read_seconds: float = 0.0,
        total_rows: int | None = None,
        counted: pandas.DataFrame | None = None,
    ) -> scmle.contracts.data.Portrait:
        """Profiles the dataset.

        A configured column that is absent from the data raises DataError
        from `exclude`.

        Args:
            frame: The rows to profile (the development partition when the
                locked test rows must not influence any statistic).
            manifest: Identity of the whole dataset.
            task: Resolved task type.
            read_seconds: Time spent reading the data (operational cost).
            total_rows: Rows in the whole dataset when `frame` is a subset.
            counted: Every row the split saw (development and test), whose
                records the leakage screen's duplication test counts, so a
                copy and its source on opposite sides of the split are seen
                as the pair they are; None counts `frame` alone.

        Returns:
            The profile including the resulting feature plan.

        Raises:
            BlockedError: If the target has missing values, no usable
                feature remains, or a monotonic constraint names a column
                that is not a numeric feature.
        """
        with threadpoolctl.threadpool_limits(
            limits=cap(self.spec.resources.cpu)
        ):
            return self.portray(
                frame, manifest, task, read_seconds, total_rows, counted
            )

    def draft(
        self,
        target: pandas.Series,
        features: dict[str, list[str]],
        statistics: Mapping[str, Mapping[str, Any]],
        dropped: dict[str, str],
    ) -> scmle.contracts.data.Blueprint:
        """Builds the feature plan before derived features are added.

        Args:
            target: The target column.
            features: Usable columns by kind (`numeric`, `categorical`,
                `datetime`, `text`).
            statistics: Column statistics by column.
            dropped: Excluded columns and the reason for each.

        Returns:
            The plan of the usable columns and the configured roles.

        Raises:
            BlockedError: If a monotonic constraint names a column that is
                not a numeric feature (`constrain`).
        """
        data = self.spec.data
        return scmle.contracts.data.Blueprint(
            numeric=tuple(features["numeric"]),
            categorical=tuple(features["categorical"]),
            text=tuple(features["text"]),
            monotonic=self.constrain(features["numeric"]),
            dropped=dropped,
            group=data.group,
            timestamp=data.time,
            weight=data.weight,
            event=data.event,
            query=data.query,
            targets=tuple(data.targets),
            value=data.value,
            treatment=data.treatment,
            binary=bool(set(pandas.unique(target.dropna())) <= {0, 1}),
            encoding=data.encoding,
            embedder=data.embedder,
            levels=len(data.order) or None,
            cardinal=tuple(
                c
                for c in features["categorical"]
                if statistics[c]["n_unique"]
                >= scmle.contracts.data.HIGH_CARDINALITY_LEVELS
            ),
        )

    @staticmethod
    def associate(
        frame: pandas.DataFrame,
        usable: list[str],
        target: pandas.Series,
        task: tasks.Task,
    ) -> tuple[list[missingness.Finding], list[str]]:
        """Tests whether each column's missingness is tied to the target.

        Args:
            frame: The rows to profile.
            usable: Numeric and categorical feature columns.
            target: The target column.
            task: Resolved task type.

        Returns:
            Every finding, and a quality note for each informative one.
        """
        found = missingness.assess(frame, usable, target, task.classification)
        return found, [
            f"missingness of '{f.column}' is associated with the target "
            f"({f.test}, effect {f.effect:.2f}, p={f.p_value:.1e})"
            for f in found
            if f.informative
        ]

    @staticmethod
    def expose(report: screen.Screen | None) -> tuple[list[str], list[str]]:
        """Turns a leakage screen report into risk findings and notes.

        Args:
            report: The screen report, or None when no screen ran.

        Returns:
            The risk findings (the warning first, if any) and the quality
            notes of the screen.
        """
        if report is None:
            return [], []
        risks = list(report.sentences())
        if report.warning:
            risks.insert(0, report.warning)
        return risks, [f"leakage screen: {note}" for note in report.notes]

    def portray(
        self,
        frame: pandas.DataFrame,
        manifest: scmle.contracts.data.Manifest,
        task: tasks.Task,
        read_seconds: float,
        total_rows: int | None,
        counted: pandas.DataFrame | None = None,
    ) -> scmle.contracts.data.Portrait:
        """Profiles the dataset under the thread cap `profile` applies.

        Args:
            frame: The rows to profile.
            manifest: Identity of the whole dataset.
            task: Resolved task type.
            read_seconds: Time spent reading the data.
            total_rows: Rows in the whole dataset when `frame` is a subset.
            counted: Every row the split saw, as `profile` describes.

        Returns:
            The profile, as `profile` describes.

        Raises:
            BlockedError: As `profile` describes.
        """
        target = frame[self.spec.data.target]
        if target.isna().any():
            raise errors.BlockedError(
                f"target '{target.name}' has {int(target.isna().sum())} "
                "missing values"
            )
        roles = self.exclude(frame)
        # ISO date text is profiled, screened and expanded as the dates it
        # is, so the screen's `cutoff` reading sees it.
        frame = columns.temporal(frame)
        statistics, dropped, features, quality = self.inspect(frame, roles)
        usable = features["numeric"] + features["categorical"]
        if not (usable or features["datetime"] or features["text"]):
            raise errors.BlockedError(
                "no usable feature columns remain after exclusions"
            )
        stamps = tuple(features["datetime"])
        derived = tuple(self.derive(frame, stamps))
        quality += self.dupes(frame, usable, task) + self.balance(target, task)
        gaps, notes = self.associate(frame, usable, target, task)
        quality += notes
        self.describe(frame, statistics, features, task)
        screened = usable + features["datetime"] + features["text"]
        report = sieve(self, frame, screened, task, total_rows, counted)
        risks, notes = self.expose(report)
        quality += notes
        target_summary, target_risks = summarize(target, task)
        base_plan = self.draft(target, features, statistics, dropped)
        dataset_statistics = fingerprint.imprint(
            frame,
            self.spec,
            task,
            base_plan,
            statistics,
            self.count(frame),
            read_seconds,
            len(risks),
            total_rows,
            self.spec.resources.budget * fingerprint.SHARE,
        )
        difficulty = dataset_statistics["ml_difficulty"]
        if difficulty.get("skipped"):
            quality.append(f"ml_difficulty skipped: {difficulty['reason']}")
        feature_plan = extend(base_plan, derived, stamps, gaps)
        return scmle.contracts.data.Portrait(
            manifest=manifest,
            statistics=statistics,
            quality=tuple(quality),
            risks=tuple(risks + target_risks),
            summary=target_summary,
            plan=feature_plan,
            overview=dataset_statistics,
            missingness=tuple(f.to_dict() for f in gaps),
            leakage={} if report is None else report.to_dict(),
        )


def extend(
    plan: scmle.contracts.data.Blueprint,
    derived: tuple[tasks.Node, ...],
    stamps: tuple[str, ...],
    gaps: Any,
) -> scmle.contracts.data.Blueprint:
    """Adds the derived calendar features and informative gaps to a plan.

    Args:
        plan: The drafted feature plan.
        derived: The calendar and trend features.
        stamps: The datetime columns they derive from.
        gaps: The missingness findings.

    Returns:
        The plan with the derived features as numeric inputs, their source
        columns as extra inputs, and the informatively missing columns.
    """
    return dataclasses.replace(
        plan,
        numeric=plan.numeric + tuple(n.name for n in derived),
        derived=derived,
        extras=tuple(c for c in stamps if derived) + plan.text,
        informative=tuple(f.column for f in gaps if f.informative),
    )
