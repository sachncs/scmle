"""Mechanisms, identifiers, limits and cost rates of the leakage screen.

The budget arithmetic (`Budget`, `Cost`) and the certificate key of a
target (`Target.family`) are computed from these constants alone.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import math
import re

import numpy

from scmle.assurance.admissibility import leakage
import scmle.certificates

logger = logging.getLogger(__name__)

DETECTOR_ID = "f4-leakage-screen"


SKILL = "skill"


MISSING = "missingness"


PURITY = "record_purity"


ECHO = "echo"


ENCODING = "encoding"


DUPLICATION = "duplication"


# A date column holding values after the declared prediction time
# (`Dataset.cutoff`): not a test but a reading of the declaration, checked in a
# run (`records.Declarations.dated`) apart from the statistical family, with its
# own certificate.
DATED = "dated"


DATED_ID = "f4-leakage-dated"


DATED_DEFECT = "leak_dated"


# A column the user declares known only after the outcome (`Dataset.known`),
# such as a call's duration when the outcome is the call's result: like
# `DATED`, a reading of the declaration outside the statistical family. It
# needs no certificate: the declaration, not a test, decides.
DECLARED = "declared"


# The moments a column can become known, relative to the prediction
# (`Dataset.known`): by the time the prediction is made, or only once the
# outcome is (`OUTCOME`), which `DECLARED` blocks.
MOMENTS = ("prediction", "outcome")


OUTCOME = "outcome"


# The ceiling of the dated and declared checks: a record of the past holds
# no value after the moment it is read, so the honest share of values after
# the cutoff (or of a column declared known after the outcome) is zero and
# any larger share is late. Not tuned: it is the limit itself.
LATE = 0.0


# The noisy copy (the label with a few entries moved, or the number plus noise)
# is the target read with errors: echo owns it. Its skill is matched by the
# other columns of an easy table (`hypotheses.rival`), so skill alone found it
# in 70 of 200 breast cancer worlds and echo in all 200. A target mean over a
# few rows (`records.Encodings.propose`) and rows copied across the split
# (`records.Table.duplication`) have mechanisms of their own.
MECHANISM_DEFECTS: Mapping[str, tuple[str, ...]] = {
    SKILL: ("leak_copy", "leak_threshold"),
    MISSING: ("leak_missing_for_class",),
    PURITY: ("leak_rare_record",),
    ECHO: ("leak_noisy_copy",),
    ENCODING: ("leak_target_mean",),
    DUPLICATION: ("leak_duplicates",),
}


# The ceiling of both record mechanisms is the largest effect honest data can
# have, not a tuned value. A group-constant column that does not read its rows'
# outcomes cannot predict the group's mean of the target more precisely than
# that mean's own sampling noise (precision at most 1,
# `records.Encodings.propose`); rows sampled from a population, however
# repetitive, cannot hold more exact pairs than the Cauchy-Schwarz bound on
# their singletons and triples allows (excess at most 1,
# `records.Table.duplication`).
NATURAL = 1.0


# The finding of the duplication mechanism names the rows, not a column.
ROWS = "(duplicate rows)"


# A word of free text: a run of letters or digits.
WORD = re.compile(r"[^\W_]+")


# Columns paired for the joint skill test: the smallest split of a target over
# two columns that hides it from each alone is a parity of two binary columns (p
# XOR q), so pairs are formed of two-level columns. Pairs are screened only
# while there are no more of them than candidate columns, so they at most double
# the skill hypotheses (and the fits `Workload.measure` counts); beyond that the
# notes say the pairs were not screened.
PAIR_LEVELS = 2


STORE_PATH = scmle.certificates.DIRECTORY / "screen_certificates.json"


KNOTS = 10


MAX_ROWS = 2000


BINARY_CLASSES = 2


MIN_CLASSES = 2


# Rows a class needs before the screen runs (`fitting.Problem.enough`): a
# cross-fitted skill holds one row out while another of its class is in the
# training folds.
HELD = 2


# Rows of a class the subsample keeps when the table has them
# (`planning.Subsample.draw`). The cross-fitting folds are drawn without the
# outcome (`fitting.folds`), so each of the `leakage.CERTIFIED.folds`
# folds (the certified settings' 5) misses a class of k rows with probability
# (1 - 1 / leakage.CERTIFIED.folds)^k; the fewest rows that bring that under
# `SCARCE_ALPHA` are ln 0.05 / ln 0.8 = 13.4, so 14.
# Chosen after C2 showed the uniform draw leaving shuttle and helena with
# classes under `HELD` (plan/claims/c2.md, cause 3), so not a confirmatory
# setting.
SCARCE_ALPHA = 0.05
SCARCE = math.ceil(
    math.log(SCARCE_ALPHA) / math.log(1 - 1 / leakage.CERTIFIED.folds)
)


# Each kind of target has its own certificate, measured on a real table of
# that kind (`benchmarks.qualification.screen_certify`). Multiclass targets
# are certified up to the number of classes measured; more classes stay
# descriptive until measured.
DETECTORS: Mapping[str, str] = {
    "binary": DETECTOR_ID,
    "multiclass": f"{DETECTOR_ID}-multiclass",
    "regression": f"{DETECTOR_ID}-regression",
}


MAX_CERTIFIED_CLASSES = 10


# Cross-fitted fits needed by the permutation test: work = permutations x skill
# columns x classes (one-vs-rest when there are more than two). In a run
# (`Vetting.vet`) the screen fits the declared time budget by a deterministic
# cap, never by a clock: a scan is predicted to take SCAN_SECONDS plus
# FIT_SECONDS of its task per row per fit (`Cost.scan`), and the real scan and
# the planted probe together may take at most SCREEN_SHARE of the budget
# (`Budget.share`): the real scan first, the probe from what is left. A fit's
# cost grows with its rows, so a fixed rate of fits per second let a 2000-row
# screen take 0.63 B instead of 0.15 B. Measured 2026-11-17 with
# OMP_NUM_THREADS=1, two runs at a time, on 11 evidence tables (every real scan
# and planted probe of `Vetting.vet` timed against `Workload.measure`): no
# scan's fixed work exceeded 0.94 s (SCAN_SECONDS = 1.0), and the seconds above
# that per row per fit were at most 6.9e-8 for classification (2000 rows x
# 13,743 fits in 2.91 s; the median per fit is 3.1e-8), so FIT_SECONDS is 8.0e-8
# with about 15 percent headroom, and at most 1.04e-8 for regression even with
# no fixed work (1.2e-8). One thread is the slowest case, so a larger thread cap
# only finishes sooner. The cap is arithmetic on rows, work and budget, so the
# same table gets the same flags on every machine. `Budget.allowance` and
# FITS_PER_SECOND are the older fits-per-second cap, kept because the certified
# `Scanner.scan` still applies it when `Scanner.screen` is called directly with
# a budget; `Vetting.vet` no longer passes one.
SCREEN_SHARE = 0.15


# The most permutations a scan draws. Resolving the smallest rank-1
# threshold `alpha / (m * H_m)` needs `B + 1 >= m * H_m / alpha`; at the
# certified `alpha` that covers a family of several thousand hypotheses,
# and a larger family is declined loudly instead of drawn for minutes.
MAX_PERMUTATIONS = 100_000


FITS_PER_SECOND = 25_000


SCAN_SECONDS = 1.0


FIT_SECONDS: Mapping[str, float] = {
    "classification": 8.0e-8,
    "regression": 1.2e-8,
}


# The rest of a scan's work, which the fits above leave out. Measured 2026-11-19
# with OMP_NUM_THREADS=1 in CPU seconds of each part of `Scanner.scan`
# (`Scanner.screen` on every column, at most 2,000 rows) on 16 OpenML tables
# (wilt, qsar-biodeg, christine, Bioresponse, APSFailure, satimage, pendigits,
# mfeat-factors, semeion, cnae-9, fabert, micro-mass, isolet, cpu_act,
# elevators, space_ga) and breast cancer, and on seeded tables whose gaps carry
# the class. Each rate is the largest measured, raised by a quarter for
# headroom, so every table is under the line:
# * Proposing (`hypotheses.propose`: each column's observed skill, echo,
#   missingness and purity) costs WAY_SECONDS per fitted column and class way
#   (one-vs-rest above two classes): the line through Bioresponse and fabert,
#   1.9 ms + 0.78 ms a way, is above every table, and a quarter more is 0.97 ms
#   a way. The rest of a column's work was re-measured 2026-12-04, after
#   `fitting.basis` and `spelling.Spelling.recode` stopped writing every row as
#   text, with the fits and tie bounds left out (`Problem.reach` patched to cap
#   every skill), on the 16 tables, breast cancer, titanic, credit-approval,
#   vehicle, Internet-Advertisements, arcene and OpenML 1457, by the kind of
#   column (`planning.Account.kinds`): a number, or a column of at most
#   `leakage.MAX_LEVELS` levels, with no gap took 0.27-0.82 ms (fabert and
#   APSFailure's one whole column highest), COLUMN_SECONDS 1.1e-3; free text
#   with no gap (titanic's name, ticket and home, whose words are read) 4.6 ms,
#   TEXT_SECONDS 5.8e-3; a column with a gap, whose missingness is tested
#   (`leakage.Missingness.test`), 2.9-5.7 ms (titanic highest, APSFailure 2.9
#   ms), GAP_SECONDS 7.1e-3.
# * Records (`records.Encodings.propose`): the orders are sorted once, rows x
#   orders at 3.3e-8 (fabert) to 3.6e-8 s (Bioresponse) each, ORDER_SECONDS
#   4.5e-8; each candidate counts the orders its share is not bounded out of
#   (`Orders.floor`, `records.Encodings.assess`), rows x orders at 1.13e-8 s
#   each (Bioresponse: 314 million in 3.6 s, where every order sorted for every
#   candidate took 63 s), RECORD_SECONDS 1.5e-8; and each candidate is tested on
#   each outcome (`records.Mean.judge`), 8.6e-5 s a test (fabert: 5,369 tests),
#   TEST_SECONDS 1.1e-4. On a small table (breast cancer, cpu_act) these parts
#   take milliseconds, inside SCAN_SECONDS.
# * Drawing (`permutation.draw`): each permutation drawn costs 4.2e-8 to 4.7e-8
#   s a row whatever reads it (DRAW_SECONDS 5.9e-8), and each active statistic
#   without a fit (missingness, purity, echo) reads it in 0.7e-9 to 1.06e-9 s a
#   row per class (quartile bin for a number), READ_SECONDS 1.4e-9.
# * Bounds (`report.Trial.conclude`): a hypothesis that can be significant is
#   bootstrapped, 0.95e-4 (APSFailure) to 1.48e-4 s (breast cancer) a row,
#   BOUND_SECONDS 1.9e-4. Left out, a wide table was predicted to need seconds
#   while proposing and records took minutes (fabert 117 s, cnae-9 39 s,
#   micro-mass and isolet 28 s, christine 19 s of a 4.5 s share): `Vetting.vet`
#   predicts them from the table's shape before proposing anything
#   (`planning.Scope.foresee`) and the whole scan once its family is formed
#   (`planning.Account.reckon`), and declines a scan that cannot fit with the
#   reason recorded.
COLUMN_SECONDS = 1.1e-3


TEXT_SECONDS = 5.8e-3


GAP_SECONDS = 7.1e-3


# A column's tie bound (`fitting.Problem.reach`, which lets `hypotheses.gauge`
# skip the skill fit of a column that cannot pass the skill ceiling) counts the
# rows of each value and class in each fold: work in rows, plus a table of
# values x classes. Measured 2026-12-04 in CPU seconds with OMP_NUM_THREADS=1 on
# a column of distinct values (the most bins) at 2,000 rows with 2, 10, 50 and
# 100 classes and at 500 rows with 50: the line through the 2- and 100-class
# columns is 3.8e-8 s a row plus 9.0e-9 s a row per class, and a quarter more,
# 4.8e-8 and 1.1e-8, is above every measurement (500 rows with 50 classes, the
# most overhead per row, took 2.9e-4 s against 3.0e-4 predicted). Columns that
# skip their fits spend their kind's rate and no WAY_SECONDS. A column out of
# the family (`pairing.peak`) has no tie bound at all: OpenML 1457 (1,500 rows,
# 50 classes) leaves 8,873 of its 10,000 columns out and bounds the rest.
TIE_SECONDS = 4.8e-8


TIE_WAY_SECONDS = 1.1e-8


WAY_SECONDS = 9.7e-4


RECORD_SECONDS = 1.5e-8


ORDER_SECONDS = 4.5e-8


TEST_SECONDS = 1.1e-4


DRAW_SECONDS = 5.9e-8


READ_SECONDS = 1.4e-9


BOUND_SECONDS = 1.9e-4


# Settling (`report.Trial.settle`, asked only of a scan over its limit) weighs
# each live hypothesis before any permutation: its bound and margin bootstraps,
# WEIGH_SECONDS a row per hypothesis, and for a skill hypothesis the rest of its
# table (`hypotheses.rival`), which refits every other single-column skill
# design once per scored class, RIVAL_SECONDS a row per such fit. Measured
# 2026-12-03 in CPU seconds with OMP_NUM_THREADS=1 on five tables: 64 near
# copies of a ten-class code (600 rows, 40,960 rival fits, 91.2 s), 40 noisy
# readings of a binary latent (600 rows, 1,600 fits, 6.0 s), APSFailure (2,000
# rows, 33 live, 5,610 fits, 5.8 s), breast cancer and sylvine. The line through
# the two slowest (1.08e-4 s a row-hypothesis, 3.54e-6 s a row-fit) is above
# every table, and a quarter more is 1.35e-4 and 4.4e-6. Settling is attempted
# only when its predicted seconds fit the limit, so a table it cannot help is
# declined as quickly as before.
WEIGH_SECONDS = 1.35e-4


RIVAL_SECONDS = 4.4e-6


# Most hypotheses one column can raise: skill, record purity, missingness,
# echo, target mean, and one pair's skill on average (pairs are capped at
# the number of candidate columns). The table adds one duplication
# hypothesis.
HYPOTHESES = 6


BATCH = 200


TIME_BLOCKS = 20


RIDGE = 1e-3


TOLERANCE = 1e-12


WORDS = {
    SKILL: "cross-fitted skill",
    MISSING: "association of being recorded with the target (Cramer's V)",
    PURITY: ("share of the other target classes the recorded values hold back"),
    ECHO: "the column read as the target itself (agreement, or R^2 unfitted)",
    ENCODING: (
        "precision of the column as its group's mean of the target, over "
        "the mean's own sampling noise"
    ),
    DUPLICATION: (
        "exact pairs of rows over the most a sample from a population holds"
    ),
    DATED: "share of the column's dates after the declared prediction time",
    DECLARED: "declared known only after the outcome (data.known)",
}


Statistic = Callable[[numpy.ndarray], numpy.ndarray]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """The kind of a target, as the certificates are keyed.

    Attributes:
        task: `classification` or `regression`.
        classes: Number of classes of the target.
    """

    task: str
    classes: int

    def family(self) -> str | None:
        """Names the kind of target, as the certificates are keyed.

        Returns:
            `binary`, `multiclass` (up to `MAX_CERTIFIED_CLASSES` classes) or
            `regression`; None for a kind no certificate covers.
        """
        if self.task == "regression":
            return "regression"
        if self.classes == BINARY_CLASSES:
            return "binary"
        if BINARY_CLASSES < self.classes <= MAX_CERTIFIED_CLASSES:
            return "multiclass"
        return None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Budget:
    """A declared time budget and the screen's part of it.

    Deterministic: the budget alone decides, not the machine's speed.

    Attributes:
        seconds: The declared budget, or None for no cap beyond
            `MAX_PERMUTATIONS` (the certification paths).
    """

    seconds: float | None

    def allowance(self) -> int | None:
        """Computes the most cross-fitted fits the screen may use.

        Returns:
            The cap, or None for no cap.
        """
        if self.seconds is None:
            return None
        return int(self.seconds * SCREEN_SHARE * FITS_PER_SECOND)

    def share(self) -> float | None:
        """Computes the seconds the real scan and the probe may take together.

        Returns:
            `SCREEN_SHARE` of the budget, or None for no cap.
        """
        if self.seconds is None:
            return None
        return self.seconds * SCREEN_SHARE


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cost:
    """Predicted upper bounds on the seconds of a scan's parts on its rows.

    Attributes:
        rows: Rows the scan sees (after `planning.Subsample.draw`).
    """

    rows: int

    def scan(
        self,
        task: str,
        work: int,
        draws: int = 0,
        reads: int = 0,
        bounds: int = 0,
    ) -> float:
        """Predicts an upper bound on the seconds of one scan's permutations.

        Args:
            task: `classification` or `regression`.
            work: Cross-fitted fits: permutations x skill columns x classes
                (one-vs-rest above two classes).
            draws: Permutations drawn (none when no statistic is active).
            reads: Permutations x active statistics without a fit x classes
                (quartile bins for a number).
            bounds: Hypotheses that can be significant, each bootstrapped.

        Returns:
            `SCAN_SECONDS + FIT_SECONDS[task] x rows x work`, plus each other
            part's rate times rows times its count.
        """
        return SCAN_SECONDS + self.rows * (
            FIT_SECONDS[task] * work
            + DRAW_SECONDS * draws
            + READ_SECONDS * reads
            + BOUND_SECONDS * bounds
        )

    def ties(self, columns: int, classes: int) -> float:
        """Predicts an upper bound on the seconds of the columns' tie bounds.

        Args:
            columns: Columns bounded (`fitting.Problem.reach`).
            classes: Classes of the target.

        Returns:
            `rows x columns x (TIE_SECONDS + TIE_WAY_SECONDS x classes)`.
        """
        return self.rows * columns * (TIE_SECONDS + TIE_WAY_SECONDS * classes)

    def settling(self, weighed: int, fits: int) -> float:
        """Predicts an upper bound on the seconds of settling a scan.

        Args:
            weighed: Live hypotheses weighed (`report.Trial.settle`).
            fits: Single-column fits of the skill hypotheses' rests
                (`hypotheses.rival`): other skill columns x scored classes,
                summed.

        Returns:
            `rows x (WEIGH_SECONDS x weighed + RIVAL_SECONDS x fits)`.
        """
        return self.rows * (WEIGH_SECONDS * weighed + RIVAL_SECONDS * fits)

    @staticmethod
    def prepare(
        columns: tuple[int, int, int],
        fitted: int,
        ways: int,
        records: tuple[int, int, int],
    ) -> float:
        """Predicts an upper bound on the seconds before any permutation.

        Args:
            columns: Candidate columns, each proposed, by kind: numbers with
                no gap, any other column with no gap, and columns with a gap
                (whose missingness is tested).
            fitted: Those whose skill is fitted, its tie bound above the skill
                ceiling (`hypotheses.gauge`); at most `columns`.
            ways: Classes of the target when more than two, else 1.
            records: The record test's work (`records.Encodings.assess`):
                rows x orders sorted once, rows x orders counted for every
                candidate, and candidates x outcomes tested.

        Returns:
            Each kind of column times its rate (`COLUMN_SECONDS`,
            `TEXT_SECONDS`, `GAP_SECONDS`), `fitted x WAY_SECONDS x ways`, and
            each record part's rate times its count.
        """
        plain, text, gaps = columns
        ordered, counted, tests = records
        return (
            plain * COLUMN_SECONDS
            + text * TEXT_SECONDS
            + gaps * GAP_SECONDS
            + fitted * WAY_SECONDS * ways
            + ORDER_SECONDS * ordered
            + RECORD_SECONDS * counted
            + TEST_SECONDS * tests
        )

    @staticmethod
    def undercut(columns: int) -> float:
        """Bounds from below what `planning.Scope.foresee` predicts.

        A caller that sees only how many columns the scan gets (the profiler's
        price of a run) may assume no less than this, whatever the columns
        hold: each column is proposed at least at the cheapest kind's rate,
        while a column may leave the family (`pairing.peak`) and so be neither
        fitted (`WAY_SECONDS`) nor bounded (`ties`), and the record test may
        count nothing. A shape whose `undercut` is over the screen's share
        therefore surely declines before proposing.

        Args:
            columns: Candidate columns the scan gets.

        Returns:
            `SCAN_SECONDS + columns x COLUMN_SECONDS`.
        """
        return SCAN_SECONDS + columns * COLUMN_SECONDS
