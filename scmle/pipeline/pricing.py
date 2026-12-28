"""What data preparation will cost, priced before it runs.

Admission (`budget.Reserve`) refuses a run whose preparation cannot fit
its budget; `Price` predicts that preparation from the table's shape.
"""

import logging
import math

import pandas

from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen.planning import Shape
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.profiling import label_noise
from scmle.pipeline import fingerprint
from scmle.pipeline import inspection
import scmle.runtime.budget

logger = logging.getLogger(__name__)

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
# (`planning.Scope.foresee`): arcene (80 rows, 9,897 columns) took 1.53 s. Wall
# seconds of `vetting.Vetting.vet` at a 30 s budget, 2026-12-04,
# OMP_NUM_THREADS=1, one at a time, load average 4-8, at the screen's most rows
# (2,000): 4,000 and 8,000 columns all reading a binary target 0.98 and 1.87 s;
# 4,000 of 26 classes 2.79 s; 4,000 noise, gap or text 0.97-1.08 s; 10,000 on
# 100 rows 1.47 s. The binary line is 0.08 s + 2.24e-4 s a column, and a class
# adds 1.88e-5 s a column: a quarter more, to two figures, is DECLINE_SECONDS
# (class term out) and DECLINE_CLASS_SECONDS, fixed part `SCAN_SECONDS`, over
# every decline measured (arcene 1.53 s against 3.76, Bioresponse 0.47/1.49,
# isolet 0.31/1.53, har 0.26/1.21, each synthetic one). Regression, not
# measured, bounds no column (`outcome.Problem.bounded`).
DECLINE_SECONDS = 2.3e-4
DECLINE_CLASS_SECONDS = 2.4e-5
# `spare` and `budget.Reserve.minimum` sum the same parts in other orders;
# under 16 terms each off by a unit roundoff (2^-53) of a sum under 1e7 s is
# 1.8e-8 s, so a microsecond keeps a squeezed run inside its budget.
SLACK = 1e-6


class Parts:
    """The prices of preparation's parts, which `Price` adds up.

    The uncapped profiling (`rest`), the difficulty baselines (`gauge`),
    the label-noise check (`noise`) and a leakage screen that declines
    before proposing (`dismiss`, `declines`), each a wall-second price of
    the table's shape and the run's budget.
    """

    @staticmethod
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

    @staticmethod
    def declines(columns: int, budget: float) -> bool:
        """Whether the leakage screen surely declines before proposing.

        Args:
            columns: Feature columns.
            budget: The run's time budget in seconds.

        Returns:
            Whether even `settings.Cost.undercut` of `KEPT` of them is over its
            share.
        """
        least = settings.Cost.undercut(math.ceil(KEPT * columns))
        return least > budget * settings.SCREEN_SHARE

    @staticmethod
    def dismiss(columns: int, classes: int) -> float:
        """Bounds the seconds of a screen that declines before proposing.

        Args:
            columns: Feature columns.
            classes: Classes of the target; 0 for regression.

        Returns:
            `settings.SCAN_SECONDS` plus, a column, `DECLINE_SECONDS` and
            `DECLINE_CLASS_SECONDS` a class.
        """
        rate = DECLINE_SECONDS + DECLINE_CLASS_SECONDS * classes
        return settings.SCAN_SECONDS + rate * columns

    @staticmethod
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

    @staticmethod
    def noise(rows: int, columns: int, classes: int, budget: float) -> float:
        """Predicts the seconds of the label-noise check as it will run.

        The check samples the rows, and on a table too wide for
        `label_noise.MIN_ROWS` rows of every column the columns, that its
        allowance (`label_noise.SHARE` of the budget) admits
        (`label_noise.Budget.plan`), and skips when one column does not fit;
        those rows and columns are priced by `label_noise.Budget.cost`, the
        single cost model the admission and this estimate share.

        Args:
            rows: Development rows.
            columns: Feature columns.
            classes: Classes of the target.
            budget: The run's time budget in seconds.

        Returns:
            `label_noise.Budget.cost` of the rows and columns checked, or 0.0
            when the check will be skipped.
        """
        limit, width = label_noise.Budget(
            columns=columns, classes=classes
        ).plan(budget * label_noise.SHARE)
        if width == 0:
            return 0.0
        return label_noise.Budget(columns=width, classes=classes).cost(
            min(rows, limit)
        )


class Price(Parts):
    """Data preparation's wall seconds: bounded (`estimate`), central."""

    @staticmethod
    def sift(rows: int, columns: int, classes: int, budget: float) -> float:
        """Predicts the seconds of the leakage screen as it will run.

        The screen declines a scan before proposing anything when its shape
        predicts more than its limit (`planning.Scope.foresee`), which is at
        least `settings.Cost.undercut` of the columns it gets; when even that of
        `KEPT` of them is over the share, it surely declines, at the price of
        the reading that predicted it (`dismiss`).

        Otherwise the screen may run; its own predictions (`foresee`, `reckon`,
        then the probe) decline any work over its limit. It is allotted the
        smaller of its share (or `Shape.bound`) and what the rest of the
        minimum run spares (`spare`), never under its least scan (that bound
        or `dismiss`): such a table is priced at the share, so refused, not
        squeezed to a sure decline. The run gives the screen this allotment
        (`allot`).

        Args:
            rows: Development rows.
            columns: Feature columns.
            classes: Classes of the target; below two means regression.
            budget: The run's time budget in seconds.

        Returns:
            `dismiss` for a sure decline (`declines`); else `spare`, held
            between the least scan and the smaller of `Shape.bound` and
            the share, or that smaller when `spare` is under the least scan.
        """
        gone = Price.dismiss(columns, classes)
        if Price.declines(columns, budget):
            return gone
        least = max(settings.Cost.undercut(math.ceil(KEPT * columns)), gone)
        limit = budget * settings.SCREEN_SHARE
        full = max(
            min(
                Shape(rows=rows, columns=columns, classes=classes).bound(),
                limit,
            ),
            gone,
        )
        room = Price.spare(rows, columns, classes, budget)
        if room < least:
            return full
        return min(full, room)

    @staticmethod
    def spare(rows: int, columns: int, classes: int, budget: float) -> float:
        """Predicts the seconds the minimum run leaves the leakage screen.

        The minimum run (`budget.Reserve.minimum`) is the first honest trial
        (`budget.Shape.cheapest`), the reserve's floor (`budget.Shape.floor`)
        and preparation: besides the screen, `rest`, `gauge` and `noise`.

        Args:
            rows: Development rows.
            columns: Feature columns.
            classes: Classes of the target; below two means regression.
            budget: The run's time budget in seconds.

        Returns:
            The budget less all of that and `SLACK`; negative: it cannot fit.
        """
        taken = Price.rest(rows, columns) + Price.gauge(
            rows, columns, classes, budget
        )
        if classes >= inspection.MIN_BALANCE_CLASSES:
            taken += Price.noise(rows, columns, classes, budget)
        shape = scmle.runtime.budget.Shape(
            rows=rows, columns=columns, classes=classes
        )
        taken += shape.cheapest() + sum(shape.floor(budget).values())
        return budget - taken - SLACK

    @staticmethod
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
        total = Price.rest(rows, columns) + Price.sift(
            rows, columns, classes, budget
        )
        total += Price.gauge(rows, columns, classes, budget)
        if classes >= inspection.MIN_BALANCE_CLASSES:
            total += Price.noise(rows, columns, classes, budget)
        return total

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
        upper = Price.estimate(rows, columns, classes, budget)
        gone = Price.dismiss(columns, classes)
        least = max(settings.Cost.undercut(math.ceil(KEPT * columns)), gone)
        priced = Price.sift(rows, columns, classes, budget)
        sifted = gone if Price.declines(columns, budget) else min(priced, least)
        central = Price.rest(rows, columns) / REST_MARGIN + sifted
        return min(upper - Price.rest(rows, columns) - priced + central, upper)

    @staticmethod
    def allot(
        spec: tasks.Config,
        frame: pandas.DataFrame,
        task: tasks.Task,
        total: int | None,
    ) -> float | None:
        """Returns the seconds the leakage screen may take, under its share.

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
            `Shape.bound`; None when the screen keeps its share or surely
            declines whatever it is given.
        """
        data = spec.data
        named = {data.target, *data.targets}
        columns = sum(1 for column in frame.columns if column not in named)
        rows = max(total or 0, len(frame))
        classes = (
            int(frame[data.target].nunique()) if task.classification else 0
        )
        budget = spec.resources.budget
        room = Price.spare(rows, columns, classes, budget)
        limit = budget * settings.SCREEN_SHARE
        full = min(
            Shape(rows=rows, columns=columns, classes=classes).bound(),
            limit,
        )
        if Price.declines(columns, budget) or room >= full:
            return None
        return max(room, 0.0)
