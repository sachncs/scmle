"""Dataset profiling: task resolution, feature typing, findings.

Profiling never fits model state. Risk findings are hypotheses, not verdicts:
a feature strongly associated with the target may be a good predictor or a
leak, and statistics alone cannot tell which. Leakage suspicion comes from
`scmle.assurance.admissibility.screen`, a permutation test with multiplicity
control, not from a fixed cutoff.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

import pandas
import threadpoolctl

from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
from scmle.assurance.admissibility.screen.report import Screen
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data.profiling import missingness
from scmle.data.validation import columns
from scmle.pipeline import fingerprint
from scmle.pipeline import inspection
from scmle.pipeline import pricing

logger = logging.getLogger(__name__)

SEVERE_IMBALANCE = 10.0
# Most math-library (OpenMP, BLAS) threads preparation runs under; the
# run's `resources.cpu` lowers it further, never raises it. Every cost model
# that prices preparation (`pricing.Price.rest`, `label_noise.Budget.cost`,
# `fingerprint.cost`, `planning.Shape.bound`) was fitted at OMP_NUM_THREADS=1,
# yet a run without `cpu` profiled under every core: madelon and philippine
# (C14) took 11.7 s and 16.1 s of a 30 s budget. Remeasured 2026-12-04
# (`label_noise.Noise.contradict`, the costliest step, five repeats each, median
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


class Assay(inspection.Inspection):
    """The per-column findings of a profile, beyond `Inspection`'s checks.

    Target and missingness associations, informative gaps, the leakage
    screen's notes and the monotonic constraints.

    Attributes:
        spec: Project specification describing column roles.
    """

    spec: tasks.Config

    @staticmethod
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

    @staticmethod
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
            kept, count = self.withhold(described["top"])
            described["top"] = kept
            if count > 0:
                described["withheld"] = count
        target = frame[self.spec.data.target]
        kinds = {kind.name: kind for kind in columns.Family.kinds}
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
        found = missingness.Missingness(
            frame, target, task.classification
        ).assess(usable)
        return found, [
            f"missingness of '{f.column}' is associated with the target "
            f"({f.test}, effect {f.effect:.2f}, p={f.p_value:.1e})"
            for f in found
            if f.informative
        ]

    @staticmethod
    def expose(report: Screen | None) -> tuple[list[str], list[str]]:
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


class Profiler(Assay):
    """Builds a `Portrait` for a dataset under a project spec.

    The column checks are `inspection.Inspection`'s and the per-column
    findings `Assay`'s; the assembly of the portrait and its feature plan
    are here.
    """

    @staticmethod
    def cap(cpu: int | None) -> int:
        """Returns the math-library threads preparation may use.

        Args:
            cpu: The run's `resources.cpu`, or None when unset.

        Returns:
            `THREADS`, lowered to `cpu` when that is smaller.
        """
        return THREADS if cpu is None else min(cpu, THREADS)

    def sieve(
        self,
        frame: pandas.DataFrame,
        names: list[str],
        task: tasks.Task,
        total: int | None,
        counted: pandas.DataFrame | None = None,
    ) -> Screen | None:
        """Screens the development rows within their allotment (`Price.allot`).

        `vetting.Vetting.vet` takes its limit as `SCREEN_SHARE` of the budget it
        gets, so it gets the budget whose share is the allotment; a declined
        report names the run's own budget and the allotment.

        Args:
            frame: The development rows.
            names: Feature columns to screen.
            task: Resolved task type.
            total: Rows in the whole dataset, or None when `frame` is all.
            counted: Every row the split saw, which the duplication test
                counts (`vetting.Vetting.vet`); None counts `frame`.

        Returns:
            The screen report, or None when no screen applies
            (`Inspection.screen`).
        """
        spec = self.spec
        limit = pricing.Price.allot(spec, frame, task, total)
        data = spec.data
        numeric = pandas.api.types.is_numeric_dtype(frame[data.target])
        if limit is None or not (task.classification or numeric):
            return self.screen(frame, names, task, counted)
        report = vetting.Vetting.certified(
            data.target,
            "classification" if task.classification else "regression",
            spec.validation.seed,
        ).vet(
            frame,
            names,
            data.group,
            data.time,
            time_budget_seconds=limit / settings.SCREEN_SHARE,
            cutoff=data.cutoff,
            known=data.known,
            counted=counted,
        )
        if not report.rationale.startswith("work limit"):
            return report
        rationale = f"work limit of {limit:.1f} s, what the minimum run of a "
        rationale += (
            f"{spec.resources.budget:g} s time budget leaves the screen"
        )
        return dataclasses.replace(report, rationale=rationale)

    @staticmethod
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
            limits=self.cap(self.spec.resources.cpu)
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
                if statistics[c]["n_unique"] >= scmle.contracts.data.CARDINALITY
            ),
        )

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
        frame = columns.Datetime.temporal(frame)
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
        report = self.sieve(frame, screened, task, total_rows, counted)
        risks, notes = self.expose(report)
        quality += notes
        target_summary, target_risks = self.summarize(target, task)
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
        feature_plan = self.extend(base_plan, derived, stamps, gaps)
        return scmle.contracts.data.Portrait(
            manifest=manifest,
            statistics=statistics,
            quality=tuple(quality),
            risks=tuple(risks + target_risks),
            summary=target_summary,
            plan=feature_plan,
            overview=dataset_statistics,
            missingness=tuple(f.encode() for f in gaps),
            leakage={} if report is None else report.encode(),
        )
