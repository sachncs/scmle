"""Which labelled rows look mislabelled?

Confident learning in its simplest form: every row is scored by a model that
never saw it (out-of-fold). A row whose given label receives a low
probability while another label receives a high one is a suspect. The
per-class threshold is the mean probability the model gives that class to
rows carrying the label, so a rare class is not flagged just for being rare.
Suspects are candidates for review, not proof of error.
"""

import dataclasses
import logging
from typing import Any
from typing import cast

import numpy
import pandas
from sklearn import ensemble
from sklearn import model_selection
import threadpoolctl

from scmle.contracts import data
from scmle.contracts import errors

logger = logging.getLogger(__name__)

MIN_CLASSES = 2
MIN_FOLDS = 2
MIN_ROWS = 50
FOLDS = 5
ESTIMATOR_MAX_ITER = 50
ESTIMATOR_MAX_LEAF_NODES = 31
MAX_ROWS = 5000
NOTE_RATE = 0.05
BINARY_CLASSES = 2
# Cost model of `Noise.contradict` (seconds, one thread):
#   seconds = BASE + CLASS x C' + COLUMN x columns
#             + CELL x rows x columns x C',
# C' the classes above two, else 1: the boosted model grows one tree per
# class above two in every round, so the cell term grows with C' too.
# BASE and CLASS were fitted 2026-11-17 on narrow evidence tables, where
# the fixed cost dominates. CELL was fitted on narrow tables too (1.5e-7)
# and so priced wide ones at a twentieth of their cost (gina: 8.8 s on
# 2,522 x 970 cells, predicted 1.1 s). Remeasured 2026-11-19
# (OMP_NUM_THREADS=1, CPU seconds, at most 4,000 rows) the seconds above
# the fixed cost were 1.3e-6 to 3.14e-6 per cell and class way on wilt,
# qsar-biodeg, APSFailure, Bioresponse, christine, mfeat-factors and
# semeion (3.24e-6 by least squares on the profiler's runs, which bound at
# 3.6e-6), so CELL is 3.6e-6. The largest measured to predicted ratio is
# then 1.06 (the 1,600-row, 30-column binary table, 0.36 s against
# 0.34 s), so MARGIN = 1.25 keeps the prediction an upper bound on every
# measured table; checked again 2026-11-19 on the sampled checks of gina
# (2.91 s on 638 rows, predicted 3.00 s) and Bioresponse (2.21 s on 348
# rows of 1,776 columns, predicted 2.99 s). A larger thread cap is not
# faster at the rows this check admits: the per-feature binning dispatch
# and thread contention outweigh the parallel gain (2026-12-04, 572 x 500:
# 4.2 s at one thread, 7.8 s at twelve), so preparation runs it at
# `profiler.THREADS`. This is the only cost model of the check:
# `Budget.affordable` admits rows by it and `scmle.pipeline.pricing.Price.noise`
# charges the preparation estimate by it, so admission and estimate cannot
# disagree.
BASE_SECONDS = 0.05
CLASS_SECONDS = 0.12
CELL_SECONDS = 3.6e-6
# Each fold bins every column before it grows a tree, whatever the rows:
# a fixed cost per column the cell term misses on a short, wide table.
# Measured 2026-12-04 (CPU seconds, one thread, `Noise.contradict` on the
# first 80 rows of arcene at 250, 500, 1,000, 1,776, 4,000 and 10,000 of its
# columns: 0.16, 0.27, 0.53, 0.93, 2.17 and 5.37 s) the cost rose 5.34e-4
# s per column, of which the cell term prices 80 x CELL = 2.88e-4; the
# rest, 2.46e-4, rounded up, is COLUMN. Without it the prediction fell
# below the measurement from 1,776 columns on (ratio 1.09 there, 1.41 at
# 10,000); with it the largest ratio on those six widths is 0.77, on 348
# rows of Bioresponse and 500 of christine (250-1,776 columns) 0.89, and
# on 300 rows of amazon_commerce_reviews (10 classes, 250-10,000 columns)
# 0.70. A table of 30 columns gains 0.0094 s, so the rows a narrow table
# checks do not change unless its allowance binds within that.
COLUMN_SECONDS = 2.5e-4
MARGIN = 1.25
# Share of the time budget the check may take. The costliest table of the
# 2026-11-17 fit (1132 rows, 111 columns, 8 classes: 1.16 s) is predicted
# at 5.8 s, past the 3 s this share gives a 60 s budget, so B = 60 checks
# 434 of its rows; a shorter budget checks fewer, and a wide table below
# `MIN_ROWS` affordable rows of every column is checked on a seeded
# sample of the columns that fits (`Budget.plan`), and skipped on record
# only when `MIN_ROWS` rows of one column do not fit.
SHARE = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Noise:
    """Rows whose label disagrees with a confident out-of-fold prediction.

    Attributes:
        suspects: Positional row indices ordered by how confident the
            disagreement is, most confident first.
        suggested: Label the model would give each suspect.
        confidence: Probability of the suggested label for each suspect.
        rate: Share of rows flagged.
        cutoffs: Mean own-label probabilities by class.
        folds: Number of out-of-fold partitions used.
        rows: Rows checked (fewer than given when an allowance subsampled).
    """

    suspects: tuple[int, ...]
    suggested: tuple[Any, ...]
    confidence: tuple[float, ...]
    rate: float
    cutoffs: tuple[float, ...] = ()
    folds: int = 0
    rows: int = 0

    @classmethod
    def contradict(
        cls,
        features: pandas.DataFrame,
        labels: pandas.Series,
        seed: int = 0,
    ) -> "Noise":
        """Flags rows whose label a model that never saw them contradicts.

        Fitting the time budget is `Check.inspect`'s job: it samples the
        rows down to what its allowance affords, or skips the check on
        record.

        Args:
            features: Numeric feature frame.
            labels: Class labels aligned with the features.
            seed: Seed for folds and the model.

        Returns:
            The suspects, most confident first, as positions in `features`.

        Raises:
            InputError: With fewer than `MIN_ROWS` rows or a single class.
        """
        values = numpy.asarray(labels)
        classes, encoded = numpy.unique(values, return_inverse=True)
        if len(values) < MIN_ROWS or len(classes) < MIN_CLASSES:
            raise errors.InputError(
                f"label-noise detection needs {MIN_ROWS}+ rows and two classes"
            )
        counts = list(numpy.bincount(numpy.asarray(encoded).ravel()))
        folds = min(FOLDS, int(min(counts)))
        if folds < MIN_FOLDS:
            raise errors.InputError("every class needs at least two rows")
        probabilities = cast(
            "numpy.ndarray",
            model_selection.cross_val_predict(
                ensemble.HistGradientBoostingClassifier(
                    max_iter=ESTIMATOR_MAX_ITER,
                    max_leaf_nodes=ESTIMATOR_MAX_LEAF_NODES,
                    random_state=seed,
                ),
                features,
                encoded,
                cv=model_selection.StratifiedKFold(
                    folds, shuffle=True, random_state=seed
                ),
                method="predict_proba",
            ),
        )
        own = probabilities[numpy.arange(len(encoded)), encoded]
        thresholds = numpy.array(
            [
                probabilities[encoded == index, index].mean()
                for index in range(len(classes))
            ]
        )
        best = probabilities.argmax(axis=1)
        flagged = (own < thresholds[encoded]) & (best != encoded)
        flagged &= (
            probabilities[numpy.arange(len(encoded)), best] >= thresholds[best]
        )
        order = numpy.flatnonzero(flagged)
        order = order[numpy.argsort(-probabilities[order, best[order]])]
        return cls(
            suspects=tuple(int(index) for index in order),
            suggested=tuple(classes[best[order]].tolist()),
            confidence=tuple(float(probabilities[i, best[i]]) for i in order),
            rate=float(flagged.mean()),
            cutoffs=tuple(float(value) for value in thresholds),
            folds=folds,
            rows=len(encoded),
        )

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A dict with the suspects, suggested labels, confidences and the
            flagged rate. `cutoffs` and `folds` are not included.
        """
        return {
            "suspects": self.suspects,
            "suggested": self.suggested,
            "confidence": self.confidence,
            "rate": self.rate,
        }

    def attest(
        self,
        input_rows: int,
        rows_checked: int,
        seed: int,
        sample_limit: int,
        columns: tuple[int, int],
    ) -> dict[str, object]:
        """Returns reproducible evidence for this label-noise check.

        Args:
            input_rows: Rows available before the bounded sample was taken.
            rows_checked: Rows actually used by the check.
            seed: Seed controlling sampling, folds, and the estimator.
            sample_limit: Maximum rows permitted by the check.
            columns: Columns given and columns checked.

        Returns:
            JSON-native quality evidence.
        """
        given, checked = columns
        return {
            "observation": "label_noise",
            "status": "flagged" if self.rate >= NOTE_RATE else "clear",
            "method": "out_of_fold_confident_disagreement",
            "thresholds": {
                "minimum_rows": MIN_ROWS,
                "minimum_classes": 2,
                "maximum_folds": FOLDS,
                "minimum_finding_rate": NOTE_RATE,
                "class_own_label_probability": list(self.cutoffs),
            },
            "sample_bounds": {
                "input_rows": input_rows,
                "rows_checked": rows_checked,
                "maximum_rows": sample_limit,
                "input_columns": given,
                "columns_checked": checked,
                "sampled": input_rows > rows_checked or given > checked,
            },
            "seed": seed,
            "metrics": {
                "suspect_rows": len(self.suspects),
                "suspect_rate": self.rate,
                "classes": len(self.cutoffs),
                "folds": self.folds,
            },
            "limitations": [
                "Suspects are candidates for label review, not proof of error.",
                (
                    "The classifier and confidence thresholds can miss "
                    "systematic or ambiguous label errors."
                ),
            ],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Budget:
    """The cost model of `Noise.contradict` for one table shape.

    Attributes:
        columns: Feature columns.
        classes: Classes of the target.
    """

    columns: int
    classes: int

    @property
    def ways(self) -> int:
        """Counts the one-vs-rest problems the cost model charges for.

        Returns:
            `classes` above two, else 1.
        """
        return self.classes if self.classes > BINARY_CLASSES else 1

    def cost(self, rows: int) -> float:
        """Predicts an upper bound on the seconds of `Noise.contradict`.

        Args:
            rows: Rows checked.

        Returns:
            `MARGIN x (BASE + CLASS x C' + COLUMN x columns + CELL x rows x
            columns x C')`.
        """
        return MARGIN * (
            BASE_SECONDS
            + CLASS_SECONDS * self.ways
            + COLUMN_SECONDS * self.columns
            + CELL_SECONDS * rows * self.columns * self.ways
        )

    def affordable(self, allowance: float) -> int:
        """Finds the most rows whose predicted `cost` fits an allowance.

        Args:
            allowance: Seconds the check may take.

        Returns:
            The rows, 0 when not even the fixed cost fits.
        """
        spare = (
            allowance / MARGIN
            - BASE_SECONDS
            - CLASS_SECONDS * self.ways
            - COLUMN_SECONDS * self.columns
        )
        if spare <= 0:
            return 0
        # The relative nudge keeps an allowance computed by `cost` for some
        # rows from losing one row to rounding.
        per = CELL_SECONDS * max(self.columns, 1) * self.ways
        return int(spare / per * (1 + 1e-9))

    def plan(self, allowance: float) -> tuple[int, int]:
        """Chooses the rows and columns the check can afford.

        Every column is kept while `MIN_ROWS` rows of them fit. On a table
        too wide for that, the per-column binning alone can exhaust the
        allowance (arcene, 10,000 columns: 2.5 s of a 3 s allowance), so the
        columns are narrowed to the most whose `MIN_ROWS` rows fit, rather
        than the check being skipped; the rows are then what that width
        affords.

        Args:
            allowance: Seconds the check may take.

        Returns:
            The most rows (at most `MAX_ROWS`) and columns to check, or
            (0, 0) when `MIN_ROWS` rows of a single column do not fit.
        """
        rows = self.affordable(allowance)
        if rows >= MIN_ROWS:
            return min(MAX_ROWS, rows), self.columns
        spare = allowance / MARGIN - BASE_SECONDS - CLASS_SECONDS * self.ways
        per = COLUMN_SECONDS + CELL_SECONDS * MIN_ROWS * self.ways
        width = (
            min(self.columns, int(spare / per * (1 + 1e-9))) if spare > 0 else 0
        )
        if width < 1:
            return 0, 0
        narrow = Budget(columns=width, classes=self.classes)
        return min(MAX_ROWS, narrow.affordable(allowance)), width


class Check:
    """A bounded label-noise check of one table, with its evidence.

    Attributes:
        features: Numeric feature frame.
        labels: Class labels aligned with the features.
        seed: Seed for bounded sampling, folds, and the model.
    """

    def __init__(
        self,
        features: pandas.DataFrame,
        labels: pandas.Series,
        seed: int = 0,
    ) -> None:
        """Holds the table the check reads.

        Args:
            features: Numeric feature frame.
            labels: Class labels aligned with the features.
            seed: Seed for bounded sampling, folds, and the model.
        """
        self.features = features
        self.labels = labels
        self.seed = seed

    def unevaluated(
        self,
        note: str | None,
        status: str,
        reason: str,
        why: str,
        rows: tuple[int, int, int],
        columns: tuple[int, int],
    ) -> data.Observation:
        """Builds the observation of a check that did not run.

        Args:
            note: The finding text, or None.
            status: `not_evaluated` or `skipped`.
            reason: The error or skip reason.
            why: The limitation sentence.
            rows: Rows given, rows used and the most rows the check could
                use.
            columns: Columns given and columns used.

        Returns:
            The observation, with JSON-native quality evidence.
        """
        given, checked, limit = rows
        width, used = columns
        key = "reason" if status == "skipped" else "error"
        return data.Observation(
            note=note,
            evidence={
                "observation": "label_noise",
                "status": status,
                "method": "out_of_fold_confident_disagreement",
                "thresholds": {
                    "minimum_rows": MIN_ROWS,
                    "minimum_classes": 2,
                    "maximum_folds": FOLDS,
                    "minimum_finding_rate": NOTE_RATE,
                },
                "sample_bounds": {
                    "input_rows": given,
                    "rows_checked": checked,
                    "maximum_rows": limit,
                    "input_columns": width,
                    "columns_checked": used,
                    "sampled": given > checked or width > used,
                },
                "seed": self.seed,
                "metrics": {key: reason},
                "limitations": [why],
            },
        )

    def skip(self, classes: int, allowance: float) -> data.Observation:
        """Records a check whose single column of `MIN_ROWS` rows did not fit.

        Args:
            classes: Classes of the target.
            allowance: Seconds the check could take.

        Returns:
            The skipped observation, its reason in the note and evidence.
        """
        rows, columns = self.features.shape
        reason = (
            f"{MIN_ROWS} rows of one column need about "
            f"{Budget(columns=1, classes=classes).cost(MIN_ROWS):.2f} s; the "
            f"allowance is {allowance:.2f} s ({SHARE:.0%} of the time budget)"
        )
        logger.info("label noise not checked: %s", reason)
        return self.unevaluated(
            f"label noise not checked: {reason}",
            "skipped",
            reason,
            "The check was skipped because it did not fit its share of the "
            "time budget.",
            (rows, 0, 0),
            (columns, 0),
        )

    def inspect(
        self,
        allowance: float | None = None,
        threads: int | None = None,
    ) -> data.Observation:
        """Runs bounded label-noise detection and retains its evidence.

        Args:
            allowance: Seconds the check may take by `Budget.cost`; the
                rows, and on a table too wide for `MIN_ROWS` rows of every
                column the columns, are sampled down to what fits
                (`Budget.plan`), and the check is skipped, with the reason
                in its evidence and note, when `MIN_ROWS` rows of one column
                do not fit. None bounds the rows by `MAX_ROWS` only.
            threads: Math-library threads the model may use (the run's
                `cpu_limit`); None leaves the libraries' default.

        Returns:
            A quality observation even when the check cannot be evaluated.
        """
        features, labels = self.features, self.labels
        input_rows = len(features)
        width = features.shape[1]
        limit, used = MAX_ROWS, width
        if allowance is not None:
            classes = int(labels.nunique())
            limit, used = Budget(columns=width, classes=classes).plan(allowance)
            if used == 0:
                return self.skip(classes, allowance)
        if used < width:
            generator = numpy.random.default_rng(self.seed)
            kept = numpy.sort(generator.choice(width, used, replace=False))
            features = features.iloc[:, kept]
        if input_rows > limit:
            rows = features.sample(limit, random_state=self.seed).index
            features, labels = features.loc[rows], labels.loc[rows]
        checked = len(features)
        logger.debug(
            "checking label noise on %d of %d rows and %d of %d columns",
            checked,
            input_rows,
            used,
            width,
        )
        try:
            with threadpoolctl.threadpool_limits(limits=threads):
                report = Noise.contradict(features, labels, self.seed)
        except ValueError as error:
            # handled: not_evaluated observation carrying the error message
            logger.warning("label noise not evaluated: %s", error)
            return self.unevaluated(
                None,
                "not_evaluated",
                str(error),
                "The check was not evaluated because its data contract was "
                "not met.",
                (input_rows, checked, limit),
                (width, used),
            )
        note = None
        if report.rate >= NOTE_RATE:
            note = (
                f"label noise: {report.rate:.0%} of {checked} checked rows "
                "have a label that a model trained without them contradicts "
                "confidently; review "
                "before trusting scores"
            )
        logger.info(
            "label noise flagged %.3f of %d checked rows", report.rate, checked
        )
        return data.Observation(
            note=note,
            evidence=report.attest(
                input_rows, checked, self.seed, limit, (width, used)
            ),
        )
