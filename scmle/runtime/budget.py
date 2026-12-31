"""Time budget planning: the post-training reserve and the smallest run.

Before training, the post-training work (final refit, diagnostics,
packaging and the holistic suite's share) is estimated from measured cost
models and held back as a `Reserve`, so trials run in a window that closes
that many seconds before the run's end (`limits.Governor.until`). A run
whose minimum (preparation, the first honest trial and the reserve's
`Shape.floor`) cannot fit, even at the point estimate of preparation when
one is given, is refused before any work (`Reserve.admit`).

Elastic and fixed parts. The bootstrap above its `RESAMPLES_MIN` draws,
the explanations and the holistic probes stop at their deadline, so the
seconds held for them are an allotment, not a cost: a run without them
still completes, with the cut recorded. The `Shape.floor` is the rest (the
refit, the least bootstrap, the other diagnostics and packaging). When the
budget is tight the elastic parts shrink first, in proportion, to what
preparation and the first trial leave (`Shape.shrink`); the minimum run
needs only the floor. The holistic part comes last: it is a share of the
seconds the search would otherwise have after its first honest trial
(`Shape.assure`), so a short budget keeps most of its trial window and the
suite records its cut probes instead.
"""

from collections.abc import Callable
import dataclasses
import logging

from scmle.contracts import errors

logger = logging.getLogger(__name__)

# Process start of a trial: 0.93 s for the first one (the forkserver boots
# and preloads numpy, pandas and sklearn), 0.07 s for later ones (macOS
# arm64, 2026-11-17, `scratchpad/train/killtime.py`). A trial window
# shorter than this cannot run a trial.
START_SECONDS = 1.0
# Cost models from the overrun diagnosis (`scratchpad/overrun.md`, 7 OpenML
# tasks at a 60 s budget, OMP_NUM_THREADS=1, two runs at a time). n is the
# row count, p the feature columns, C' the classes when more than two, else
# 1. Each constant is the fitted coefficient of its model. Preparation has
# its own estimate (`scmle.pipeline.pricing.Price.estimate`), which the
# caller passes to `Reserve.provision`.
# The first trial of the run on the cheapest model: 1.86 s on 52,035 rows,
# 0.6-1.4 s on 702-2,949 rows; START_SECONDS plus 2e-5 s per row covers
# all seven.
CHEAPEST_RATE = 2e-5
# The first honest trial: five-fold cross-validation of the linear model
# (imputation, scaling, logistic regression), the cheapest learner that is
# not a baseline. On the eleven wide tables C14 refused (gina, madelon,
# philippine, Bioresponse, christine, Internet-Advertisements, isolet,
# cnae-9, har, fabert, micro-mass: 571-4,000 rows, 308-1,776 columns,
# OMP_NUM_THREADS=1, 2026-11-19) it took 1.1e-7 to 5.18e-7 s per row and
# column; the largest, rounded up, bounds it. Its process start is the
# later-trial one, inside START_SECONDS' margin.
LINEAR_CELL = 6e-7
# Boosting: one round of one tree costs at most 1.81e-8 s per row and
# column on the same eleven tables (8e-9 to 1.81e-8; 77-194 rounds),
# rounded up. A default fit stops early after about `BOOSTED_ROUNDS`
# rounds: the untuned shrinkage 0.05 needs about twice the 100 rounds
# scikit-learn runs at 0.1 (`scmle.models.sklearn.classical.SHRINKAGE`),
# which the measured 77-194 confirm; a class adds a tree per round.
BOOSTED_CELL = 2e-8
BOOSTED_ROUNDS = 200
FOLDS = 5
# metric_uncertainty bootstrap: R = min(2000, max(200, 4e6 / t)) resamples
# of the t = 0.2 n test rows. The diagnostic caches the model's two
# predictions of the test rows once and scores each resample from them,
# so a resample costs the same on 10,000 columns as on ten. Its per-
# resample cost model (`scmle.evaluation.bootstrap`, fitted on 21
# classification and 10 regression runs) is RESAMPLE_SECONDS +
# RESAMPLE_ROW t + RESAMPLE_CLASS t (C - 2) for classification and
# RESAMPLE_REGRESSION + RESAMPLE_REGRESSION_ROW t for regression; the
# constants are copied here because this layer cannot import the
# evaluation one, and tests/unit/test_reserve.py holds them equal. The
# fitted cost times RESAMPLE_MARGIN is the diagnostic's own upper envelope
# (`scmle.evaluation.diagnostics.MARGIN`: the largest measured-to-fitted
# ratio over the 31 runs, 1.46, rounded up). The earlier model charged
# 7.6e-6 s per column per resample, fitted before the cache: 15 s of a
# RESAMPLES_MIN bootstrap on arcene (10,000 columns), whose full 2,000
# resamples on amazon_commerce_reviews (300 test rows, 10,000 columns,
# 50 classes) took 7.1 s (2026-12-04, 240 s budget, load average ~30).
TEST_SHARE = 0.2
RESAMPLE_WORK = 4e6
RESAMPLES_MIN = 200
RESAMPLES_MAX = 2000
RESAMPLE_SECONDS = 5.3e-4
RESAMPLE_ROW = 2.0e-6
RESAMPLE_CLASS = 3.1e-7
RESAMPLE_REGRESSION = 3.6e-4
RESAMPLE_REGRESSION_ROW = 3.5e-8
RESAMPLE_MARGIN = 1.5
# The two cached predictions (labels and probabilities) of the test rows,
# before the resamples. A linear model predicts both in at most 1.28e-8 s
# per row and column (six shapes: 20-800 rows, 617-10,000 columns, 2-50
# classes). A default boosted model (BOOSTED_ROUNDS rounds of C' trees)
# takes PREDICT_ROUND + PREDICT_TREE C' s per row and round: fitted
# through the binary (5.4e-7 at C' = 1) and 26-class (3.9e-6) shapes, it
# covers the other two (3.6e-7 binary, 1.7e-6 at 20 classes). Measured
# with OMP_NUM_THREADS=1 at load average ~45 (2026-12-04,
# `scratchpad/predcell.py`), which inflates them. The final model is one
# or the other, so the larger is charged, times RESAMPLE_MARGIN.
PREDICT_CELL = 1.3e-8
PREDICT_ROUND = 4.0e-7
PREDICT_TREE = 1.4e-7
# The bootstrap checks its deadline before each resample and draws what
# fits (skipping below `RESAMPLES_MIN`), like the explanations below, so it
# gets a share of the budget, never less than its `RESAMPLES_MIN` cost and
# never more than its full cost. The full bootstrap took at most 3.6 s (6 %
# of 60 s) on the seven tasks; with the 1.5 margin of the diagnostics' cost
# models that is 9 %, rounded up to 10 %. Without the share, the earlier
# column term of 2,000 resamples held 15-153 s of a 30 s budget on wide
# tables (C14: Bioresponse, gina, arcene).
BOOTSTRAP_SHARE = 0.1
# Calibration, slices, robustness and adversarial validation together took
# 0.8-1.7 s on the seven tasks; held at the largest rounded up.
OTHER_DIAGNOSTIC_SECONDS = 2.0
# Permutation importance and pairwise interaction stop at their deadline,
# so they get a share of the budget rather than a cost: they took 1.7-6.6 s
# (3-11 % of 60 s) on six of the seven tasks, MIC's 22.9 s is reduced.
EXPLAIN_SHARE = 0.1
# Final refit, decision threshold and serving measurement took 1.0-3.9 s,
# at most 6.5 % of 60 s; the share is about 1.5 times that. Selection
# falls back to a cheaper candidate whose refit fits (selecting.Selection).
REFIT_SHARE = 0.1
# Packaging (learning curve, conformal fold fits) took 0.3-0.6 s when no
# fold fit ran late (4.7 and 6.3 s when one did); each fit now checks the
# clock first, so the share only has to cover the first fold fits.
PACKAGE_SHARE = 0.05
# Packaging's integrity work (building the bundle with its drift reference,
# then its novelty model, saving, certifying and the report) has a part per
# feature column that no deadline can cut; the reservation holds it, so the
# trial window closes early enough for it whenever the budget has room. The
# floor (admission) leaves it out: it would refuse in-envelope wide tables
# at 30 s (C14), and `stages.cost.Schedule.hold` still holds it back from the
# diagnostics when the reserve is shrunk below it. The constants are
# `scmle.pipeline.stages.cost`'s
# (`BUILD_COLUMN`, `SEAL_COLUMN`), with the same derivation: the largest
# per-column cost measured under load (2026-12-04, macOS arm64, synthetic
# 2,000 x 5,000 and amazon_commerce_reviews 1,500 x 10,000), rounded up.
BUILD_COLUMN = 6e-4
SEAL_COLUMN = 2.2e-3
BINARY_CLASSES = 2
# A refusal after preparation (`scmle.pipeline.stages.training`) suggests a
# budget from the seconds that preparation took; a retry prepares again, a
# second draw of the same time. On the 35
# measured tables of `scmle.pipeline.pricing.Price.rest`
# (`tests/unit/test_refusal.py` holds them), the log of measured to fitted
# preparation has standard deviation s = 0.192; the log ratio of two
# independent preparations of one table then has standard deviation
# s x sqrt(2), and its one-sided 1 - RETRY_ALPHA upper prediction bound is
# exp(t(1 - RETRY_ALPHA, n - 1) x s x sqrt(2)) = exp(1.691 x 0.192 x 1.414)
# = 1.58 for n = 35. The spread between tables includes the model's misfit,
# so it bounds the run-to-run spread of one table from above. It widens
# only the suggestion (`Reserve.smallest` given measured seconds), never
# admission. A suggestion from the estimate gets none: the estimate is
# already a 1 - REST_ALPHA prediction bound for a single new run
# (`pricing.REST_MARGIN`), and the retry is that run.
RETRY_ALPHA = 0.05
RETRY_MARGIN = 1.58
# The reserve part of the holistic suite's default probes, held before the
# first trial so the probes and the report diagnostics no longer compete
# for the same seconds at the run's end. Its seconds are the configured
# share (`assurance.budget`) of the spare: the budget less preparation, the
# first honest trial (`Shape.cheapest`, the minimum admission guarantees
# the search) and the other reserve parts. The share's derivation
# (`scmle.contracts.tasks.holistic.SHARE`) counts the suite's 3 fits against
# a search's 12, so it is a share of the seconds search and suite divide,
# not of the whole budget, which also pays preparation, the refit, the
# report diagnostics and packaging. The part is wholly elastic: every probe
# checks its deadline and one that cannot start is recorded `skipped` with
# a `budget:` reason (decision L6), so the floor holds none of it and a
# spare of 0 holds a part of 0 s, never an omitted suite.
HOLISTIC = "holistic"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """The shape a cost model reads: rows, feature columns and classes.

    Attributes:
        rows: Rows the work runs on (training, fit or test rows, as each
            method says).
        columns: Feature columns.
        classes: Target classes (0 for regression).
        assured: Share of the spare held for the holistic suite
            (`HOLISTIC`, `assure`); 0 holds no part for it.
    """

    rows: float
    columns: int = 0
    classes: int = 0
    assured: float = 0.0

    def factor(self) -> int:
        """Returns C', the class factor of the cost models.

        Returns:
            The class count when above two, else 1.
        """
        return self.classes if self.classes > BINARY_CLASSES else 1

    def cheapest(self) -> float:
        """Estimates the seconds of the run's first honest trial.

        The baseline runs first, then the cheapest learner that is not one;
        the planner puts that learner first when the boosted one would
        outlast the trial window (`scmle.pipeline.rules.Budget`), so a wide
        table gets a model in the window this cost bounds. `rows` are the
        training rows.

        Returns:
            The process start and per-row cost of the baseline trial plus
            the per-cell cost of the linear trial.
        """
        return (
            START_SECONDS
            + CHEAPEST_RATE * self.rows
            + LINEAR_CELL * self.rows * self.columns
        )

    def grow(self) -> float:
        """Estimates the seconds of one default boosted fit, an upper bound.

        `rows` are the fit's training rows.

        Returns:
            `BOOSTED_ROUNDS` rounds of `factor` trees at the largest
            measured `BOOSTED_CELL` seconds per row and column.
        """
        return (
            BOOSTED_CELL
            * BOOSTED_ROUNDS
            * self.factor()
            * self.rows
            * self.columns
        )

    def boosted(self, members: int = 1) -> float:
        """Estimates the seconds of a default boosted trial.

        `rows` are the training rows.

        Args:
            members: Fits per model: a committee's size
                (`scmle.pipeline.rules.Situation.committee`), 1 for a single
                fit.

        Returns:
            `FOLDS` models on the rows outside one fold, each `members` fits
            (`grow`).
        """
        fold = dataclasses.replace(self, rows=self.rows * (FOLDS - 1) / FOLDS)
        return FOLDS * members * fold.grow()

    def predict(self) -> float:
        """Estimates the seconds of the bootstrap's two cached predictions.

        `rows` are the test rows.

        Returns:
            `RESAMPLE_MARGIN` times the larger of the linear model's per-cell
            and the default boosted model's per-round prediction cost.
        """
        linear = PREDICT_CELL * self.rows * self.columns
        tree = PREDICT_ROUND + PREDICT_TREE * self.factor()
        boosted = tree * BOOSTED_ROUNDS * self.rows
        return RESAMPLE_MARGIN * max(linear, boosted)

    def bootstrap(self, draws: float | None = None) -> float:
        """Estimates the seconds of the metric-uncertainty bootstrap.

        `rows` are the test rows.

        Args:
            draws: Resamples, or None for the number the diagnostic plans.

        Returns:
            The two cached predictions (`predict`) plus `RESAMPLE_MARGIN`
            times the fitted cost of the resamples, which does not depend on
            the columns.
        """
        tested = self.rows
        if draws is None:
            draws = min(
                RESAMPLES_MAX,
                max(RESAMPLES_MIN, RESAMPLE_WORK / max(tested, 1)),
            )
        if self.classes:
            resample = (
                RESAMPLE_SECONDS
                + RESAMPLE_ROW * tested
                + RESAMPLE_CLASS
                * tested
                * max(self.classes - BINARY_CLASSES, 0)
            )
        else:
            resample = RESAMPLE_REGRESSION + RESAMPLE_REGRESSION_ROW * tested
        return self.predict() + RESAMPLE_MARGIN * draws * resample

    def tested(self) -> "Shape":
        """Returns the shape of the test rows held out of these rows.

        Returns:
            The same columns and classes on `TEST_SHARE` of the rows,
            rounded.
        """
        return dataclasses.replace(self, rows=round(TEST_SHARE * self.rows))

    def reservation(self, budget: float) -> dict[str, float]:
        """Estimates the post-training work held back from the trial window.

        `rows` are the training rows.

        Args:
            budget: The time budget in seconds.

        Returns:
            Seconds for `refit` (final refit, threshold and measurement),
            `diagnostics` (the bootstrap's share, the other diagnostics and
            an explanation share) and `package` (learning curve and conformal
            fold fits, plus `BUILD_COLUMN` and `SEAL_COLUMN` per column).
            The holistic part depends on the time left, so `shrink` adds
            it (`assure`).
        """
        tested = self.tested()
        least = tested.bootstrap(RESAMPLES_MIN)
        full = tested.bootstrap()
        return {
            "refit": REFIT_SHARE * budget,
            "diagnostics": min(full, max(least, BOOTSTRAP_SHARE * budget))
            + OTHER_DIAGNOSTIC_SECONDS
            + EXPLAIN_SHARE * budget,
            "package": PACKAGE_SHARE * budget
            + (BUILD_COLUMN + SEAL_COLUMN) * self.columns,
        }

    def assure(self, spare: float) -> float:
        """Estimates the holistic suite's part of the reserve.

        The suite takes `assured` of the spare and the search keeps the
        rest, beside the first honest trial it was admitted with, so the
        suite never takes the search's minimum and on a short budget takes
        little of its window (`HOLISTIC`).

        Args:
            spare: Seconds the budget leaves after preparation, the first
                honest trial (`cheapest`) and the other reserve parts.

        Returns:
            `assured` times the spare, never negative.
        """
        return self.assured * max(spare, 0.0)

    def floor(self, budget: float) -> dict[str, float]:
        """Estimates the post-training work that cannot stop at a deadline.

        `rows` are the training rows.

        Args:
            budget: The time budget in seconds.

        Returns:
            Seconds by part, as `reservation` names them: the refit share,
            the `RESAMPLES_MIN` bootstrap and the other diagnostics, the
            package share; the explanation share, the bootstrap's draws above
            its least and packaging's work per column are left out, and
            the holistic part (`HOLISTIC`, wholly elastic) is not held.
        """
        return {
            "refit": REFIT_SHARE * budget,
            "diagnostics": self.tested().bootstrap(RESAMPLES_MIN)
            + OTHER_DIAGNOSTIC_SECONDS,
            "package": PACKAGE_SHARE * budget,
        }

    def shrink(self, budget: float, room: float) -> dict[str, float]:
        """Fits the reserve into the seconds left, cutting elastic parts first.

        Args:
            budget: The time budget in seconds.
            room: Seconds the budget leaves after preparation and the first
                honest trial.

        Returns:
            Each part at its `floor` plus the same fraction of its elastic
            seconds (`reservation` less `floor`): all of them when the full
            reserve fits in `room`, none when not even the floor does. When
            `assured` is positive, `HOLISTIC` follows with its share of what
            `room` leaves after those parts (`assure`).
        """
        full = self.reservation(budget)
        least = self.floor(budget)
        elastic = sum(full.values()) - sum(least.values())
        spare = room - sum(least.values())
        kept = 1.0 if elastic <= 0 else min(max(spare / elastic, 0.0), 1.0)
        held = {
            part: least[part] + kept * max(full[part] - least[part], 0.0)
            for part in full
        }
        if self.assured > 0.0:
            held[HOLISTIC] = self.assure(room - sum(held.values()))
        return held


@dataclasses.dataclass
class Reserve:
    """Seconds of a time budget held back for post-training work.

    Attributes:
        budget: The time budget in seconds.
        parts: Seconds held back by part (`refit`, `diagnostics`,
            `package` and, when `assured` is positive, `HOLISTIC`), the
            elastic ones shrunk to what the estimated preparation leaves
            and the holistic one its share of the spare (`Shape.shrink`);
            empty until `provision`.
        shape: Rows, feature columns and classes the reserve was estimated
            for, or None before `provision`.
        estimate: The preparation cost model, seconds from rows, columns,
            classes and budget (`pricing.Price.estimate`); None until
            `provision`, read through `prepared`.
        assured: Share of the spare held for the holistic suite
            (`Shape.assured`), set by `provision`.
    """

    budget: float
    parts: dict[str, float] = dataclasses.field(default_factory=dict)
    shape: tuple[int, int, int] | None = None
    estimate: Callable[[int, int, int, float], float] | None = None
    assured: float = 0.0

    @property
    def total(self) -> float:
        """Seconds held back from the trial window for post-training work."""
        return sum(self.parts.values())

    def provision(
        self,
        rows: int,
        columns: int,
        classes: int,
        estimate: Callable[[int, int, int, float], float],
        *,
        assured: float = 0.0,
    ) -> dict[str, float]:
        """Estimates and holds the post-training reserve for a table.

        Args:
            rows: Training rows.
            columns: Feature columns.
            classes: Target classes (0 for regression).
            estimate: The preparation cost model (`pricing.Price.estimate`),
                used by `minimum` and `smallest`.
            assured: Share of the spare held for the holistic suite
                (`assurance.budget`, `Shape.assure`); 0 holds no part for
                it.

        Returns:
            The reserve by part (see `Shape.reservation`), its elastic parts
            shrunk to what the estimated preparation and the first honest
            trial leave of the budget (`Shape.shrink`).
        """
        self.shape = (rows, columns, classes)
        self.estimate = estimate
        self.assured = assured
        self.settle(estimate(rows, columns, classes, self.budget))
        return dict(self.parts)

    def settle(self, prepared: float) -> dict[str, float]:
        """Refits the reserve to the seconds preparation took or will take.

        Args:
            prepared: Seconds of preparation, estimated or measured.

        Returns:
            The reserve by part, as `provision` returns it.

        Raises:
            InputError: If `provision` has not run.
        """
        shape = self.form()
        room = self.budget - prepared - shape.cheapest()
        self.parts = shape.shrink(self.budget, room)
        return dict(self.parts)

    def minimum(self, prepared: float | None = None) -> float:
        """Estimates the seconds of the smallest complete run.

        Args:
            prepared: Seconds preparation actually took, or None to use the
                estimate.

        Returns:
            Preparation plus the first honest trial plus the reserve's
            `floor`.

        Raises:
            InputError: If `provision` has not run.
        """
        shape = self.form()
        if prepared is None:
            prepared = self.prepared(self.budget)
        least = shape.floor(self.budget)
        return prepared + shape.cheapest() + sum(least.values())

    def smallest(self, prepared: float | None = None) -> int:
        """Estimates the smallest budget the minimum run fits in.

        Parts of preparation and of the reserve are shares of the budget, so
        the budget is searched: the smallest whole number of seconds whose
        minimum run fits in it. Measured preparation grows with the budget
        as its share-capped parts do, so it is shifted, not scaled, to each
        budget tried by the estimate's growth from this budget (the seconds
        the estimate adds, never below what was measured), and taken
        `RETRY_MARGIN` times slower, so a retry at this budget whose
        preparation varies within the measured spread still fits; the
        estimate is already an upper prediction bound and is taken as is.
        The estimate never exceeds a fixed part plus 0.25 s per budget
        second (its share-capped parts; a leakage screen squeezed to what
        the minimum run spares climbs faster only until it reaches its
        share) and `0.25 x RETRY_MARGIN` is under one, so the search
        always ends.

        Args:
            prepared: Seconds preparation actually took, or None to use the
                estimate for each budget tried.

        Returns:
            The budget in whole seconds.
        """
        base = self.prepared(self.budget)
        high = 1
        while not self.fits(high, prepared, base):
            high *= 2
        low = high // 2
        while high - low > 1:
            middle = (low + high) // 2
            if self.fits(middle, prepared, base):
                high = middle
            else:
                low = middle
        return high

    def fits(self, budget: int, prepared: float | None, base: float) -> bool:
        """Whether the minimum run fits in a budget tried by `smallest`.

        Args:
            budget: The budget tried, in whole seconds.
            prepared: Seconds preparation actually took, or None to use the
                estimate at `budget`.
            base: The estimate at this reserve's own budget.

        Returns:
            True if preparation, the first honest trial and the floor at
            `budget` fit in it.
        """
        estimated = self.prepared(budget)
        if prepared is None:
            done = estimated
        else:
            done = RETRY_MARGIN * (prepared + max(estimated - base, 0.0))
        shape = self.form()
        reserve = sum(shape.floor(budget).values())
        return done + shape.cheapest() + reserve <= budget

    def prepared(self, budget: float) -> float:
        """Estimates the seconds of preparation at a budget.

        Args:
            budget: The time budget in seconds.

        Returns:
            What the preparation cost model gives for the provisioned shape.

        Raises:
            InputError: If `provision` has not run.
        """
        rows, columns, classes = self.measured()
        if self.estimate is None:
            logger.debug("reserve used before provision")
            raise errors.InputError("provision the reserve before using it")
        return self.estimate(rows, columns, classes, budget)

    def form(self) -> Shape:
        """Returns the shape the reserve was estimated for, as a `Shape`.

        Returns:
            Training rows, feature columns and classes, with the holistic
            share (`assured`).

        Raises:
            InputError: If `provision` has not run.
        """
        rows, columns, classes = self.measured()
        return Shape(
            rows=rows, columns=columns, classes=classes, assured=self.assured
        )

    def measured(self) -> tuple[int, int, int]:
        """Returns the shape the reserve was estimated for.

        Returns:
            Rows, feature columns and classes.

        Raises:
            InputError: If `provision` has not run.
        """
        if self.shape is None:
            logger.debug("reserve used before provision")
            raise errors.InputError("provision the reserve before using it")
        return self.shape

    def admit(
        self, prepared: float | None = None, central: float | None = None
    ) -> None:
        """Refuses a run whose minimum cannot fit in the budget.

        Up front the preparation estimate is an upper prediction bound, so
        a run it refuses may still fit once preparation is measured. Given
        `central`, the point estimate of preparation, the run is refused
        up front only when the minimum run at that point does not fit;
        when only the bound refuses, the decision is deferred to measured
        preparation (the first trial's refit of the reserve,
        `limits.Governor.skip`, and the first-trial gate after it).

        Args:
            prepared: Seconds preparation actually took, or None to use the
                estimate.
            central: The point estimate of preparation's seconds, consulted
                only when `prepared` is None; None refuses on the bound.

        Raises:
            BlockedError: If preparation, the first honest trial and the
                reserve's floor exceed the budget (at `central` when given);
                the message and details name the estimate and the smallest
                budget that would fit the bound.
        """
        estimate = self.minimum(prepared)
        if estimate <= self.budget:
            return
        if prepared is None and central is not None:
            point = self.minimum(central)
            if point <= self.budget:
                logger.info(
                    "admitted on the point estimate: minimum run %.1f s at "
                    "the point, %.1f s at the bound, %.0f s budget; measured "
                    "preparation decides",
                    point,
                    estimate,
                    self.budget,
                )
                return
            estimate = point
        smallest = self.smallest(prepared)
        least = sum(self.form().floor(self.budget).values())
        raise errors.BlockedError(
            f"the {self.budget} s time budget cannot fit the minimum run "
            f"(preparation, the first honest trial and {least:.1f} s "
            f"reserved for the final refit, diagnostics and packaging), "
            f"estimated at {estimate:.1f} s; the smallest budget that fits "
            f"is about {smallest} s",
            {
                "estimate_seconds": round(estimate, 2),
                "smallest_budget_seconds": smallest,
                "reserve_seconds": dict(self.parts),
            },
        )
