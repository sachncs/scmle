"""Dataset fingerprint: the dimensions that drive decision intelligence.

Covers shape, types, missingness, target, features, relationships, data
structure, quality, operational cost and risk. Statistics preserve
uncertainty: they describe the data and raise hypotheses, never verdicts.
"""

from collections.abc import Mapping
import dataclasses
import itertools
import logging
import math
import time
from typing import Any
from typing import Self

import numpy
import pandas
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline

from scmle.contracts import records
from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data import reference
from scmle.data.validation import columns
from scmle.preparation import preprocessing

logger = logging.getLogger(__name__)

BYTES_PER_MB = 1024 * 1024
SAMPLE_ROWS = 5000
MAX_CORRELATION_COLUMNS = 150
MIN_CORRELATION_COLUMNS = 2
MIN_SPREADS = 2
REDUNDANT_CORRELATION = 0.95
MAX_REDUNDANT_PAIRS = 20
THIRDS = 3
CO_MISSING = 0.8
TEXT_MEAN_LENGTH = 40
DIFFICULTY_ROWS = 2000
DIFFICULTY_FOLDS = 3
BINARY_CLASSES = 2
# Cost model of `Difficulty.gauge` (seconds, one thread), fitted 2026-11-17 on
# the 15 evidence tables (OMP_NUM_THREADS=1, two runs at a time):
#   seconds = BASE + CELL x rows x columns x C'^CLASS_POWER,
# rows capped at DIFFICULTY_ROWS, C' the classes above two, else 1. The
# largest measured to predicted ratio was 1.56 (a 60-column text table
# subsampled to 1535 rows, re-measured two runs at a time: 3.12 s against
# 2.00 s), so MARGIN = 1.75 keeps about a tenth of headroom above every
# measured table. A larger thread cap only finishes sooner.
BASE_SECONDS = 0.11
CELL_SECONDS = 9.0e-6
CLASS_POWER = 0.75
MARGIN = 1.75
# Share of the time budget the baselines may take. At B = 60 it gives 3 s,
# which covers 13 of the 15 measured tables on all DIFFICULTY_ROWS rows; the
# two widest multiclass tables (predicted 7.7 s and 3.9 s) are subsampled.
SHARE = 0.05
# Fewest rows the baselines run on: DIFFICULTY_FOLDS folds of 50 rows, the
# smallest table the label-noise check accepts (`label_noise.MIN_ROWS`).
MIN_DIFFICULTY_ROWS = 150


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """The rows, columns and classes the baselines' cost model charges for.

    Attributes:
        rows: Rows available; at most `DIFFICULTY_ROWS` are used.
        columns: Feature columns.
        classes: Classes of the target (below two for regression).
    """

    rows: int
    columns: int
    classes: int

    def ways(self) -> int:
        """Counts the one-vs-rest problems the cost model charges for.

        Returns:
            `classes` above two, else 1.
        """
        return self.classes if self.classes > BINARY_CLASSES else 1

    def cost(self) -> float:
        """Predicts an upper bound on the seconds of `Difficulty.gauge`.

        Returns:
            `MARGIN x (BASE + CELL x rows x columns x C'^CLASS_POWER)`.
        """
        used = min(self.rows, DIFFICULTY_ROWS)
        weight = math.pow(self.ways(), CLASS_POWER)
        return MARGIN * (
            BASE_SECONDS + CELL_SECONDS * used * self.columns * weight
        )

    @classmethod
    def affordable(cls, columns: int, classes: int, allowance: float) -> Self:
        """The shape with the most rows whose predicted `cost` fits.

        Args:
            columns: Feature columns.
            classes: Classes of the target (below two for regression).
            allowance: Seconds the baselines may take.

        Returns:
            The shape whose rows are at most `DIFFICULTY_ROWS`; 0 rows when
            not even the fixed cost fits.
        """
        spare = allowance / MARGIN - BASE_SECONDS
        if spare <= 0:
            return cls(rows=0, columns=columns, classes=classes)
        ways = cls(rows=0, columns=columns, classes=classes).ways()
        per = CELL_SECONDS * max(columns, 1) * math.pow(ways, CLASS_POWER)
        # The relative nudge keeps an allowance computed by `cost` for some
        # rows from losing one row to rounding.
        rows = min(DIFFICULTY_ROWS, int(spare / per * (1 + 1e-9)))
        return cls(rows=rows, columns=columns, classes=classes)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unavailable:
    """Baselines that could not be scored, or were skipped for the budget.

    Attributes:
        reason: Why no baseline score is reported.
        skipped: Whether the baselines were skipped before reading a row,
            because `MIN_DIFFICULTY_ROWS` rows do not fit the allowance.
    """

    reason: str
    skipped: bool = False

    def layout(self) -> records.Layout:
        """The `ml_difficulty` entry of the fingerprint.

        Returns:
            `available` False, `skipped` True when skipped, and the reason.
        """
        found: records.Layout = {"available": False}
        if self.skipped:
            found["skipped"] = True
        found["reason"] = self.reason
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Baselines:
    """The cross-validated scores of the difficulty baselines.

    Attributes:
        metric: The scoring name.
        rows: Rows the baselines ran on.
        scores: Mean finite score of the constant, linear and non-linear
            baselines, by name.
        separable: Whether the linear score measures class separability
            (classification).
        seconds: Seconds the cross-validation took.
    """

    metric: str
    rows: int
    scores: Mapping[str, float]
    separable: bool
    seconds: float

    def layout(self) -> records.Layout:
        """The `ml_difficulty` entry of the fingerprint.

        Returns:
            `available` True, the scoring metric, the rows used, the three
            baseline scores, the nonlinearity gain, the headroom over the
            constant baseline, the separability (the linear score for
            classification, else None) and the seconds taken.
        """
        scores = self.scores
        return {
            "available": True,
            "metric": self.metric,
            "rows": self.rows,
            "constant_baseline": scores["constant"],
            "linear_baseline": scores["linear"],
            "nonlinear_baseline": scores["nonlinear"],
            "nonlinearity_gain": scores["nonlinear"] - scores["linear"],
            "headroom_over_constant": scores["nonlinear"] - scores["constant"],
            "separability": scores["linear"] if self.separable else None,
            "seconds": self.seconds,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    """The table a fingerprint describes, and its column-level measures.

    Attributes:
        frame: The dataset.
        spec: Project specification, naming the target, group, time and id
            columns.
        task: Resolved task type.
        plan: Feature plan, naming the numeric, categorical, text and
            dropped columns.
        statistics: Per-column statistics already computed.
    """

    frame: pandas.DataFrame
    spec: tasks.Config
    task: tasks.Task
    plan: scmle.contracts.data.Blueprint
    statistics: Mapping[str, records.Layout] = dataclasses.field(
        default_factory=dict
    )

    def features(self) -> pandas.DataFrame:
        """The feature columns of the plan.

        Returns:
            The frame's numeric then categorical feature columns.
        """
        return self.frame[list(self.plan.features)]

    def redundant(self) -> list[dict[str, Any]]:
        """Finds strongly correlated numeric feature pairs.

        Returns:
            Up to `MAX_REDUNDANT_PAIRS` pairs with |Pearson r| above the
            threshold, strongest first.
        """
        names = list(self.plan.numeric)[:MAX_CORRELATION_COLUMNS]
        if len(names) < MIN_CORRELATION_COLUMNS:
            return []
        sample = self.frame[names].astype(float)
        if len(sample) > SAMPLE_ROWS:
            sample = sample.sample(SAMPLE_ROWS, random_state=0)
        matrix = sample.corr().abs().to_numpy()
        pairs: list[dict[str, Any]] = [
            {
                "a": names[i],
                "b": names[j],
                "correlation": float(matrix[i, j]),
            }
            for i, j in itertools.combinations(range(len(names)), 2)
            if matrix[i, j] >= REDUNDANT_CORRELATION
        ]
        pairs.sort(key=lambda pair: float(pair["correlation"]), reverse=True)
        return pairs[:MAX_REDUNDANT_PAIRS]

    def ordering(self) -> float:
        """Measures drift along row order.

        Compares the first and last third of the rows. A high value means the
        data's distribution changes along row order, hinting at temporal
        shift worth a temporal validation scheme.

        Returns:
            The largest adjusted PSI over the numeric columns; 0.0 if there
            are fewer than 90 rows or no numeric columns.
        """
        frame, numeric = self.frame, self.plan.numeric
        if len(frame) < 3 * 30 or not numeric:
            return 0.0
        size = len(frame) // THIRDS
        head, tail = frame.iloc[:size], frame.iloc[-size:]
        worst = 0.0
        for column in numeric:
            ref = reference.Deciles.fit(head[column])
            worst = max(worst, ref.adjust(tail[column]))
        return float(worst)

    def summarise(self) -> dict[str, Any]:
        """Summarizes how the feature values go missing together.

        Returns:
            The number of distinct row-level missingness patterns, the share
            of the most common non-empty pattern, and how many column pairs
            go missing together (indicator correlation above 0.8).
        """
        missing = self.features().isna()
        holes = missing.loc[:, missing.any()]
        if holes.empty:
            return {
                "pattern_count": 1,
                "top_pattern_share": 0.0,
                "co_missing": 0,
            }
        keys = holes.astype(int).astype(str).agg("".join, axis=1)
        counts = keys.value_counts()
        silent = "0" * holes.shape[1]
        partial = counts[counts.index != silent]
        pairs = 0
        if holes.shape[1] > 1:
            corr = holes.astype(float).corr().abs().to_numpy()
            together = (corr > CO_MISSING) & ~numpy.eye(len(corr), dtype=bool)
            pairs = int(together.sum() // 2)
        return {
            "pattern_count": len(counts),
            "top_pattern_share": float(partial.iloc[0] / len(keys))
            if len(partial)
            else 0.0,
            "co_missing": pairs,
        }

    def texts(self) -> list[str]:
        """Finds categorical columns holding free text rather than labels.

        Returns:
            The non-numeric categorical, text and dropped columns whose mean
            string length exceeds `TEXT_MEAN_LENGTH`.
        """
        frame, plan = self.frame, self.plan
        found = []
        for name in (*plan.categorical, *plan.text, *plan.dropped):
            if name not in frame.columns or pandas.api.types.is_numeric_dtype(
                frame[name]
            ):
                continue
            lengths = frame[name].dropna().astype(str).str.len()
            if len(lengths) and lengths.mean() > TEXT_MEAN_LENGTH:
                found.append(name)
        return found

    def magnitudes(self) -> float:
        """Measures the orders of magnitude between the numeric columns.

        Returns:
            The base-10 logarithm of the ratio of the largest to the smallest
            positive standard deviation; 0.0 with fewer than two such
            columns.
        """
        frame = self.frame
        spreads = [
            float(frame[c].astype(float).std())
            for c in self.plan.numeric
            if frame[c].astype(float).std() > 0
        ]
        if len(spreads) < MIN_SPREADS:
            return 0.0
        return float(numpy.log10(max(spreads) / min(spreads)))

    def absence(self) -> records.Layout:
        """Summarises the missing values of the feature columns.

        Returns:
            The overall missing rate, the columns and share of rows with a
            missing value, and the missingness patterns.
        """
        missing = self.features().isna()
        return {
            "overall_rate": float(missing.to_numpy().mean())
            if missing.size
            else 0.0,
            "columns_with_missing": int(missing.any().sum()),
            "rows_with_any_missing": float(missing.any(axis=1).mean())
            if missing.size
            else 0.0,
            "patterns": self.summarise(),
        }

    def structure(self) -> dict[str, Any]:
        """Describes group and temporal structure.

        Returns:
            A mapping with `groups` (group count, mean rows per group, share
            of repeated entities) and `time` (range, unparseable count and
            whether the rows are in time order) for the columns that are
            configured.
        """
        frame, data = self.frame, self.spec.data
        result: dict[str, Any] = {}
        if data.group:
            counts = frame[data.group].value_counts()
            result["groups"] = {
                "column": data.group,
                "n_groups": len(counts),
                "mean_rows_per_group": float(counts.mean()),
                "repeated_entity_share": float((counts > 1).mean()),
            }
        if data.time:
            times = pandas.to_datetime(frame[data.time], errors="coerce")
            valid = times.dropna()
            result["time"] = {
                "column": data.time,
                "unparseable": int(times.isna().sum()),
                "start": str(valid.min()) if len(valid) else None,
                "end": str(valid.max()) if len(valid) else None,
                "monotonic": bool(valid.is_monotonic_increasing),
            }
        return result


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Difficulty(Table):
    """Cheap baselines that show how hard the table's problem looks."""

    def contenders(self) -> tuple[str, records.Layout]:
        """The difficulty baselines of the task and their score.

        Returns:
            The scoring name and the constant, linear and non-linear
            estimators.
        """
        if self.task.classification:
            scoring = (
                "roc_auc"
                if self.task is tasks.Task.BINARY
                else "balanced_accuracy"
            )
            estimators = {
                "constant": dummy.DummyClassifier(strategy="prior"),
                "linear": linear_model.LogisticRegression(max_iter=300),
                "nonlinear": ensemble.HistGradientBoostingClassifier(
                    max_iter=60, random_state=0
                ),
            }
        else:
            scoring = "r2"
            estimators = {
                "constant": dummy.DummyRegressor(),
                "linear": linear_model.Ridge(),
                "nonlinear": ensemble.HistGradientBoostingRegressor(
                    max_iter=60, random_state=0
                ),
            }
        return scoring, estimators

    def crossval(self, sample: pandas.DataFrame) -> Baselines | Unavailable:
        """Cross-validates each baseline behind the standard preprocessing.

        Args:
            sample: The rows to score on, with the features and the target.

        Returns:
            The mean finite score of each baseline, or the reason one could
            not be scored.
        """
        features = sample[list(self.plan.features)]
        target = sample[self.spec.data.target]
        scoring, estimators = self.contenders()
        options = scmle.contracts.data.Preprocessing(scale=True)
        started = time.monotonic()
        scores: dict[str, float] = {}
        try:
            for name, estimator in estimators.items():
                layout = preprocessing.Layout(plan=self.plan)
                model = pipeline.Pipeline(
                    [("prep", layout.build(options)), ("model", estimator)]
                )
                result = model_selection.cross_val_score(
                    model,
                    features,
                    target,
                    cv=DIFFICULTY_FOLDS,
                    scoring=scoring,
                )
                finite = numpy.asarray(result, dtype=float)
                finite = finite[numpy.isfinite(finite)]
                if not finite.size:
                    return Unavailable(
                        reason=f"{name} baseline produced no finite scores"
                    )
                scores[name] = float(numpy.mean(finite))
        except ValueError as error:
            # handled: reported as available False with the reason
            logger.debug("the difficulty baselines could not be scored")
            return Unavailable(reason=str(error)[:200])
        return Baselines(
            metric=scoring,
            rows=len(sample),
            scores=scores,
            separable=self.task.classification,
            seconds=time.monotonic() - started,
        )

    def gauge(self, allowance: float | None = None) -> records.Layout:
        """Runs cheap baselines that show how hard the problem looks.

        A few-second cross-validation on a subsample compares a constant
        predictor, a linear model and a boosted-tree model, so the planner
        and the user can see the headroom: baseline performance, the gain
        from non-linearity, and (for classification) how separable the
        classes are. Baselines are hypotheses about difficulty, not model
        selection.

        Args:
            allowance: Seconds the baselines may take by `Shape.cost`; the
                rows are sampled down to what fits. None uses
                `DIFFICULTY_ROWS` rows.

        Returns:
            The layout of `Unavailable` when a baseline cannot be scored or
            `MIN_DIFFICULTY_ROWS` rows do not fit `allowance`, else that of
            `Baselines`.
        """
        frame = self.frame
        limit = DIFFICULTY_ROWS
        if allowance is not None:
            classes = (
                int(frame[self.spec.data.target].nunique())
                if self.task.classification
                else 1
            )
            width = len(self.plan.features)
            limit = Shape.affordable(width, classes, allowance).rows
            if limit < min(MIN_DIFFICULTY_ROWS, len(frame)):
                need = Shape(
                    rows=MIN_DIFFICULTY_ROWS, columns=width, classes=classes
                ).cost()
                logger.info("difficulty baselines skipped for the budget")
                return Unavailable(
                    reason=(
                        f"{MIN_DIFFICULTY_ROWS} rows need about {need:.2f} s; "
                        f"the allowance is {allowance:.2f} s"
                    ),
                    skipped=True,
                ).layout()
        sample = frame
        if len(sample) > limit:
            sample = sample.sample(limit, random_state=0)
        return self.crossval(sample).layout()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Fingerprint(Difficulty):
    """The dataset-level fingerprint of a table."""

    def tally(self) -> dict[str, int]:
        """Counts the columns of each kind.

        Returns:
            The numeric, categorical, datetime, text-like and id-like counts.
        """
        statistics, plan = self.statistics, self.plan
        kinds = {
            kind: sum(1 for s in statistics.values() if s["kind"] == kind)
            for kind in ("numeric", "categorical", "datetime")
        }
        kinds["text_like"] = len(self.texts())
        kinds["id_like"] = sum(
            1
            for reason in plan.dropped.values()
            if reason.startswith("id-like")
        ) + len(self.spec.data.identifiers)
        return kinds

    def aim(self) -> records.Layout:
        """Describes the target: its classes, or its skew and outliers.

        Returns:
            The cardinality, with the entropy, rarest class count and
            imbalance ratio for classification, else the skew and outlier
            rate.
        """
        target = self.frame[self.spec.data.target]
        block: records.Layout = {"cardinality": int(target.nunique())}
        if self.task.classification:
            counts = target.value_counts()
            block |= {
                "entropy_bits": columns.Categorical.entropy(target),
                "min_class_count": int(counts.min()),
                "imbalance_ratio": float(counts.iloc[0] / counts.iloc[-1]),
            }
        else:
            values = target.astype(float)
            block |= {
                "skew": float(numpy.nan_to_num(values.agg("skew"))),
                "outlier_rate": columns.Quantitative.rate(values),
            }
        return block

    def characterise(self) -> records.Layout:
        """Summarises the feature columns.

        Returns:
            The largest categorical cardinality, the mean numeric outlier
            rate, the orders of magnitude of the numeric scales and the mean
            categorical entropy.
        """
        statistics, plan = self.statistics, self.plan
        return {
            "max_cardinality": max(
                (statistics[c]["n_unique"] for c in plan.categorical),
                default=0,
            ),
            "mean_outlier_rate": float(
                numpy.mean(
                    [
                        statistics[c].get("outlier_rate", 0.0)
                        for c in plan.numeric
                    ]
                )
            )
            if plan.numeric
            else 0.0,
            "scale_orders_of_magnitude": self.magnitudes(),
            "mean_categorical_entropy_bits": float(
                numpy.mean(
                    [statistics[c]["entropy_bits"] for c in plan.categorical]
                )
            )
            if plan.categorical
            else 0.0,
        }

    def relate(self) -> records.Layout:
        """Summarises how the columns relate to each other and the target.

        Returns:
            The redundant numeric pairs and the largest target association.
        """
        return {
            "redundant_numeric_pairs": self.redundant(),
            "max_target_association": max(
                (
                    s.get("target_association", 0.0)
                    for s in self.statistics.values()
                ),
                default=0.0,
            ),
        }

    def imprint(
        self,
        duplicates: int,
        seconds: float,
        flags: int,
        total: int | None = None,
        allowance: float | None = None,
    ) -> records.Layout:
        """Assembles the dataset-level fingerprint.

        Args:
            duplicates: Number of duplicate rows.
            seconds: Time spent reading the data.
            flags: Number of leakage hypotheses raised.
            total: Rows in the whole dataset when `frame` is only the
                development partition.
            allowance: Seconds `gauge` may take, or None for no cap.

        Returns:
            A JSON-serializable mapping grouped by fingerprint dimension.
        """
        frame, plan = self.frame, self.plan
        features = self.features()
        numeric = (
            features[list(plan.numeric)]
            if plan.numeric
            else features.iloc[:, :0]
        )
        zero = (
            float((numeric.fillna(1) == 0).to_numpy().mean())
            if numeric.size
            else 0.0
        )
        block = self.aim()
        return {
            "shape": {
                "rows": len(frame),
                "total_rows": total if total is not None else len(frame),
                "columns": frame.shape[1],
                "effective_samples": len(frame) - duplicates,
                "sparsity": zero,
            },
            "types": self.tally(),
            "missingness": self.absence(),
            "target": block,
            "features": self.characterise(),
            "relationships": self.relate(),
            "ml_difficulty": self.gauge(allowance),
            "structure": self.structure(),
            "quality": {
                "duplicate_rows": duplicates,
                "duplicate_share": duplicates / max(len(frame), 1),
            },
            "operational": {
                "memory_mb": float(
                    frame.memory_usage(deep=True).sum() / BYTES_PER_MB
                ),
                "read_seconds": seconds,
                "feature_count": len(plan.features),
            },
            "risk": {
                "leakage_hypotheses": flags,
                "order_drift_psi": self.ordering(),
                "rare_classes": self.task.classification
                and block["min_class_count"] < self.spec.validation.folds * 2,
            },
        }
