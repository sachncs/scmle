"""Dataset profiling: task resolution, feature typing, findings.

Profiling never fits model state. Risk findings are hypotheses, not verdicts:
a feature strongly associated with the target may be a good predictor or a
leak, and statistics alone cannot tell which. Leakage suspicion comes from
`scmle.assurance.admissibility.screen`, a permutation test with multiplicity
control, not from a fixed cutoff.
"""

from collections.abc import Mapping
import dataclasses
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

SEVERE_IMBALANCE = 10.0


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
# whatever its rows (arcene, 100 x 10,000: 40 s). Admission gates a
# wall-clock budget (`limits.Governor` reads time.monotonic), so the model
# is fitted to wall seconds, not CPU seconds. Fitted 2026-12-02 on the 30
# development-split real tables of C14 (custody's `development`, which
# decides nothing; 100-4,000 rows, 6-10,000 columns), as wall seconds from
# `Project(...)` to the training stage less those three parts, at a 120 s
# budget, OMP_NUM_THREADS=1, four runs at a time as C14 runs them
# (`refusal.PARALLEL`), on a laptop at load average 21-25
# (`tests/unit/test_refusal.py` holds the measurements): least squares on
# the relative error gives 1.20, 3.98e-5, 2.62e-3 and 1.77e-7, stated to
# two figures.
REST_BASE = 1.2
REST_ROW = 4.0e-5
REST_COLUMN = 2.6e-3
REST_CELL = 1.8e-7
# The margin is the one-sided 1 - REST_ALPHA upper prediction bound of a
# new table's measured-to-fitted ratio: exp(m + t(1 - REST_ALPHA, n - 1) x
# s x sqrt(1 + 1/n)) over the n = 30 log ratios (m = 0.058, s = 0.21),
# 1.52. One development table (har, 1.89) lies above it. It is not a bound
# on wide tall tables: the wide validation tables, never fitted on, exceed
# it for gina, fabert, isolet and Internet-Advertisements (5-41 %).
REST_ALPHA = 0.05
REST_MARGIN = 1.52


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


def noise(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts the seconds of the label-noise check as it will run.

    The check samples the rows its allowance (`label_noise.SHARE` of the
    budget) admits by `label_noise.cost` and skips below
    `label_noise.MIN_ROWS`; those rows are priced by that same cost model,
    the single one the admission and this estimate share.

    Args:
        rows: Development rows.
        columns: Feature columns.
        classes: Classes of the target.
        budget: The run's time budget in seconds.

    Returns:
        `label_noise.cost` of the rows checked, or 0.0 when the check will
        be skipped.
    """
    admitted = label_noise.affordable(
        columns, classes, budget * label_noise.SHARE
    )
    if admitted < label_noise.MIN_ROWS:
        return 0.0
    checked = min(rows, label_noise.MAX_ROWS, admitted)
    return label_noise.cost(checked, columns, classes)


def estimate(rows: int, columns: int, classes: int, budget: float) -> float:
    """Predicts an upper bound on the seconds of data preparation.

    Preparation is reading and profiling the development rows: the leakage
    screen and its probe, the difficulty baselines and, for classification,
    the label-noise check. The screen and the baselines are capped at their
    share of the budget (`screen.SCREEN_SHARE`, `fingerprint.SHARE`), so
    their part is the smaller of their predicted cost and their share; the
    label-noise check is priced as it will run (`noise`); the rest, which
    grows with rows x columns, is `rest`.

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
    total = rest(rows, columns)
    total += min(
        screen.bound(rows, columns, classes), budget * screen.SCREEN_SHARE
    )
    total += min(
        fingerprint.cost(rows, columns, classes), budget * fingerprint.SHARE
    )
    if classes >= inspection.MIN_BALANCE_CLASSES:
        total += noise(rows, columns, classes, budget)
    return total


def withhold(statistics: Mapping[str, dict[str, Any]]) -> None:
    """Drops from each column's `top` the levels too rare to publish.

    The statistics are written to `dataset_profile.json`. A level shared by
    fewer than `artifacts.FLOOR` rows (k-anonymity at k = 5) can single out the
    rows that hold it, such as a name or an identifier, so it is withheld;
    the column then records how many of its listed levels were withheld.

    Args:
        statistics: Per-column statistics; updated in place.
    """
    for described in statistics.values():
        top = described.get("top")
        if top is None:
            continue
        kept = {k: n for k, n in top.items() if n >= artifacts.FLOOR}
        described["top"] = kept
        if len(kept) < len(top):
            described["withheld"] = len(top) - len(kept)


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
        feature_columns: list[str],
        task: tasks.Task,
    ) -> None:
        """Records each feature's descriptive association with the target.

        These two numbers feed the dataset fingerprint only. They carry no
        cutoff and raise no finding; leakage suspicion comes from
        `leakage_screen`.

        Args:
            frame: The dataset.
            statistics: Per-column statistics; updated in place with
                `target_association` and `missingness_association`.
            feature_columns: Feature columns to describe.
            task: Resolved task type.
        """
        target = frame[self.spec.data.target]
        for name in feature_columns:
            series = frame[name]
            kind = columns.categorize(series)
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

        Returns:
            The profile including the resulting feature plan.

        Raises:
            BlockedError: If the target has missing values, no usable
                feature remains, or a monotonic constraint names a column
                that is not a numeric feature.
        """
        with threadpoolctl.threadpool_limits(limits=self.spec.resources.cpu):
            return self.portray(frame, manifest, task, read_seconds, total_rows)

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
            group_column=data.group,
            time_column=data.time,
            weight_column=data.weight,
            event_column=data.event,
            query_column=data.query,
            target_columns=tuple(data.targets),
            value_column=data.value,
            treatment_column=data.treatment,
            binary_outcome=bool(set(pandas.unique(target.dropna())) <= {0, 1}),
            text_encoding=data.encoding,
            embedding_model=data.embedder,
            ordinal_levels=len(data.order) or None,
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
    ) -> scmle.contracts.data.Portrait:
        """Profiles the dataset under the thread cap `profile` applies.

        Args:
            frame: The rows to profile.
            manifest: Identity of the whole dataset.
            task: Resolved task type.
            read_seconds: Time spent reading the data.
            total_rows: Rows in the whole dataset when `frame` is a subset.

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
        withhold(statistics)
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
        self.describe(frame, statistics, usable, task)
        report = self.leakage_screen(
            frame, usable + features["datetime"] + features["text"], task
        )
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
            risk_findings=tuple(risks + target_risks),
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
        informative_missing=tuple(f.column for f in gaps if f.informative),
    )
