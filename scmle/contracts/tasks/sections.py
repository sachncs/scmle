"""The sections of a project configuration other than the feature graph.

Each section is a `records.Spelled` part. A field takes the last word of its
stored key; a dotted key (`rolling.horizon`) nests the field under a shared
object, and `spelling` is the step to that stored layout. A section's
`vocabulary` maps each old (version-1) field name to its stored key, and
`former` each old name to its field: a configuration, keyword or attribute
in the old spelling still works for one release, with a DeprecationWarning.
"""

from collections.abc import Mapping
import datetime
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import TYPE_CHECKING
import warnings

import pydantic

from scmle.contracts import records
from scmle.contracts.tasks import kinds


def succeed(
    vocabulary: Mapping[str, str], exceptions: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Returns the field that replaced each old field name.

    Args:
        vocabulary: Old field name to stored key.
        exceptions: Old field name to a field that is not the last word of
            its stored key.

    Returns:
        Old field name to field name: the last word of the stored key
        (`rolling.horizon` is `horizon`) unless `exceptions` names another.
    """
    fields = {old: key.rpartition(".")[2] for old, key in vocabulary.items()}
    return fields | dict(exceptions or {})


def spell(
    vocabulary: Mapping[str, str], former: Mapping[str, str] | None = None
) -> records.Migration:
    """Builds the step from a section's field layout to its stored layout.

    Args:
        vocabulary: Old field name to stored key; a dotted key nests the
            field under the object named before the dot.
        former: Old field name to field name, or None for the step from the
            old (version-1) field layout, which `Config.anchor` hashes.

    Returns:
        The step to the stored layout; the fields stored under their own
        name are left alone.
    """
    keys = {
        (former or {}).get(old, old): key for old, key in vocabulary.items()
    }
    keys = {name: key for name, key in keys.items() if name != key}
    flat = {name: key for name, key in keys.items() if "." not in key}
    groups: dict[str, dict[str, str]] = {}
    for name, key in keys.items():
        if "." in key:
            group, leaf = key.split(".")
            groups.setdefault(group, {})[name] = leaf
    return records.nest(flat, groups=groups)


def warn(kind: type[pydantic.BaseModel], names: Mapping[str, str]) -> None:
    """Warns that old names were used.

    Args:
        kind: The section or configuration class.
        names: Each old name used to its replacement.
    """
    listed = ", ".join(f"{old} -> {new}" for old, new in sorted(names.items()))
    warnings.warn(
        f"{kind.__name__}: old names are deprecated and will be removed in "
        f"the next release ({listed})",
        DeprecationWarning,
        stacklevel=3,
    )


def normalize(kind: type["Section"], raw: Any) -> records.Layout:
    """Returns a section, given in any spelling, keyed by field name.

    The stored layout, the field names and the old field names (with a
    DeprecationWarning) are all read. Code that edits a dumped section
    writes a name next to the stored key it dumped (`resources.budget`
    beside `limits.memory`, or an old `resources.budget`
    beside `budget`); the edit is the value meant, so an old name wins over
    its field and a field over its nested stored key.

    Args:
        kind: The section's class.
        raw: The section, a mapping in any spelling, or None.

    Returns:
        The section's fields as a dict keyed by field name.
    """
    layout = (
        raw.model_dump()
        if isinstance(raw, pydantic.BaseModel)
        else dict(raw or {})
    )
    used = {old: new for old, new in kind.former.items() if old in layout}
    if used:
        warn(kind, used)
    for old, new in used.items():
        layout[new] = layout.pop(old)
    for old, key in kind.vocabulary.items():
        name = kind.former[old]
        group, dot, leaf = key.partition(".")
        if name in layout and dot and isinstance(layout.get(group), Mapping):
            rest = {k: v for k, v in layout[group].items() if k != leaf}
            layout[group] = rest
            if not rest:
                layout.pop(group)
    if set(layout) - set(kind.model_fields):
        layout = kind.spelling.downgrade(layout)
    return layout


class Section(records.Spelled):
    """A configuration section stored with single-word keys.

    Attributes:
        vocabulary: Old (version-1) field name to stored key, for each
            field renamed; the hash is taken on the old layout.
        former: Old field name to the field that replaced it. The old names
            are read, as keys, keywords and attributes, with a
            DeprecationWarning for one release.
        retired: Old member name to the member that replaced it, read as
            an attribute with a DeprecationWarning for one release.
    """

    vocabulary: ClassVar[dict[str, str]] = {}
    former: ClassVar[dict[str, str]] = {}
    retired: ClassVar[dict[str, str]] = {}

    @pydantic.model_validator(mode="before")
    @classmethod
    def migrate(cls, raw: Any) -> Any:
        """Reads any spelling (see `normalize`).

        Args:
            raw: The section, keyword arguments, or a value pydantic will
                reject.

        Returns:
            The layout keyed by field name, or `raw` unchanged when it is not
            a mapping.
        """
        if not isinstance(raw, Mapping):
            return raw
        return normalize(cls, raw)

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Reads an old field or member name, with a warning.

            Args:
                name: The attribute name.

            Returns:
                The value of the field or member that replaced it.
            """
            kind = type(self)
            new = kind.former.get(name) or kind.retired.get(name)
            if new is None:
                return super().__getattr__(name)
            warn(kind, {name: new})
            return getattr(self, new)


class Dataset(Section):
    """Where the data lives and what its columns mean.

    Attributes:
        uri: Where the data lives.
        target: Target column.
        modality: Dataset family declared by the caller. Only `tabular` has
            a supported execution path; every declared modality must still
            pass the capability registry before a run can train a model.
        identifiers: Identifier columns (never features).
        group: Entity column for grouped and series data.
        time: Column ordering the rows in time.
        cutoff: The prediction time, as ISO 8601 text (`2020-01-01`): the
            moment the rows' features are read for a prediction, such as
            the date of a training snapshot. A date column holding values
            after it was not known then, and the leakage screen blocks it.
            None (the default) declares none, and no date is read that way.
        temporal: Also give the time column to the model as a
            feature (a numeric stamp stays numeric; a date becomes date
            parts). Off by default because a model that keys on absolute
            time must extrapolate into the future.
        known: Column to when it becomes known, relative to the prediction:
            `prediction` (by the time the prediction is made, as every
            column is taken to be when it is not listed) or `outcome` (only
            once the outcome is, such as a call's duration when the outcome
            is the call's result). The leakage screen blocks a feature
            declared `outcome`: exclude it (`unavailable`) or
            correct the declaration. Empty (the default) declares nothing
            and is left out of the stored configuration, so its hash is the
            one it had before the field existed.
        excluded: Columns never used.
        unavailable: Columns only known after the outcome.
        delays: For columns whose value becomes known only some
            rows after the row it describes (for example a monthly report
            published a quarter later), the number of rows of delay. The
            model then sees the value from that many rows earlier; the raw
            column is excluded. Needs `time`.
        monotonic: Numeric feature to +1 or -1: the prediction
            must never fall (+1) or never rise (-1) as the feature grows,
            other features held fixed. Only models that can enforce this
            are planned (binary classification and regression).
        order: For ordinal tasks, the target's labels from lowest to
            highest (for example `["low", "medium", "high"]`). Every label in
            the data must be listed and every listed label must occur.
        treatment: For uplift tasks, the 0/1 column saying whether a
            row received the treatment; the target is the outcome. Never a
            feature; not needed at prediction time.
        memory: Largest in-memory size of the dataset. A file
            bigger than this is read in batches: the locked rows are chosen
            by hashing row positions, development uses a bounded random
            sample, and the locked rows are scored by streaming them all.
            Needs a Parquet or CSV file and random or stratified
            validation.
        training: With a streamed file, `sample` trains on the development
            sample; `stream` also passes the whole development partition
            through the final model in batches (incremental models only).
        horizon: For forecasting, how many steps ahead to predict. The
            target column is then the series' value, and the framework adds
            one target per step ahead (`<value>__h1 .. <value>__h<horizon>`)
            and lag / rolling features of the value.
        value: The series' value column (set from `target`).
        period: Rows per season (for example 7 for daily data with
            a weekly cycle); adds a seasonal lag and a seasonal baseline.
        lags: Lags (in rows) of the value to use as features;
            defaults to 1, 2, 3 and 7.
        windows: Rolling-window sizes for mean and spread features;
            defaults to 3 and 7.
        calendar: Date parts of the time column to add as features
            (for example `["dayofweek", "month"]`; needs a datetime column).
        targets: For multi-label, multi-output and forecast tasks, every
            target column (at least two distinct, the first equal to
            `target`). Binary 0/1 columns for `multilabel`, numeric ones for
            `multioutput`; filled in for `forecast` from `horizon`.
        encoding: How free-text columns become features: `tfidf`
            (default) or `embedding` (a pretrained sentence-embedding model
            run in the PyTorch worker; falls back to TF-IDF if unavailable).
        embedder: Sentence-embedding model for `encoding`.
        query: For ranking tasks, the column identifying the query
            (or session) each row belongs to; the target is the relevance
            grade. Never a feature; not needed at prediction time.
        event: For survival tasks, the 0/1 column saying whether the
            event was observed (1) or the row was censored (0); the target
            is then the time to the event or to censoring. Never a feature.
        reference: A file with a recent sample of the population the model
            will serve (same feature columns). The development rows are
            compared with it and a gap is reported as a data-quality finding.
        unlabeled: What to do with rows whose target is missing: `block`
            (refuse, the default), `ignore` (set them aside and report how
            many), or `pseudo_label` (classification only: label the rows the
            model is confident about and train on them, but only if that
            wins in cross-validation).
        confidence: Smallest top-class probability trusted
            when pseudo-labeling.
        weight: Numeric column of non-negative per-row weights (for
            example survey weights or recency). Rows count in training by
            their weight; the column is never a feature and is not needed
            at prediction time. Test metrics are also reported weighted.
        sensitive: Columns describing groups of people (for example
            sex or age band). They are not hidden from the model unless also
            excluded; the fairness report compares outcomes across them.
        baseline: With a charter that has a cost model and a binary
            task, the 0/1 decisions of the current process. Never a feature.
            A rule is frozen on the exploration rows and the claim that it
            beats the current process is registered in the ledger and tested
            once on the confirmation set (`baseline_report.json`).
        comparator: What the baseline claim is about. `frozen_rule`
            (default) is the logistic rule frozen on the exploration rows;
            `selected_model` defers the opening of the confirmation set until
            the model selection is frozen and tests that model instead.
        ingest: Path of an ingest plan (JSON) that names a database and
            the as-of views to synthesize features from. Needs a charter with
            an `ingest` block (charter format 7 or later); the table then
            needs the ingest plan's key and moment columns. The synthesized
            columns are added
            before the split.
        action: With a charter decision block, the 0/1 action
            the current process logged. Never a feature.
        propensity: With a charter decision block and
            `action`, the recorded probability that action 1
            was taken. Never a feature. It lets
            the run estimate the frozen rule's off-policy value on the
            locked rows (`policy_value.json`); without it that file says
            `not_assessable`.
        draft: Path of the `framing_draft.json` that `scmle frame`
            wrote for the charter. A claim that depends on an LLM-filled field
            of an unsigned charter stays `unverified`.
    """

    vocabulary: ClassVar[dict[str, str]] = {
        "id_columns": "identifiers",
        "group_column": "group",
        "time_column": "time",
        "time_as_feature": "temporal",
        "excluded_columns": "excluded",
        "unavailable_at_prediction": "unavailable",
        "feature_delays": "delays",
        "sensitive_columns": "sensitive",
        "monotonic_constraints": "monotonic",
        "weight_column": "weight",
        "event_column": "event",
        "memory_budget_gb": "memory",
        "treatment_column": "treatment",
        "value_column": "value",
        "seasonal_period": "period",
        "forecast_lags": "forecast.lags",
        "forecast_windows": "forecast.windows",
        "forecast_calendar": "forecast.calendar",
        "text_encoding": "encoding",
        "embedding_model": "embedder",
        "query_column": "query",
        "ordinal_order": "order",
        "reference_uri": "reference",
        "pseudo_label_confidence": "confidence",
        "baseline_column": "baseline",
        "baseline_subject": "comparator",
        "framing_draft": "draft",
        "propensity_column": "propensity",
        "logged_action_column": "action",
        "ingest_plan": "ingest",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    uri: str
    target: str
    modality: kinds.DatasetModality = "tabular"
    identifiers: list[str] = pydantic.Field(default_factory=list)
    group: str | None = None
    time: str | None = None
    cutoff: str | None = None
    known: dict[str, Literal["prediction", "outcome"]] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    temporal: bool = False
    excluded: list[str] = pydantic.Field(default_factory=list)
    unavailable: list[str] = pydantic.Field(default_factory=list)
    delays: dict[str, int] = pydantic.Field(default_factory=dict)
    sensitive: list[str] = pydantic.Field(default_factory=list)
    monotonic: dict[str, int] = pydantic.Field(default_factory=dict)
    weight: str | None = None
    event: str | None = None
    memory: float | None = pydantic.Field(default=None, gt=0)
    training: Literal["sample", "stream"] = "sample"
    treatment: str | None = None
    horizon: int | None = pydantic.Field(default=None, ge=1)
    value: str | None = None
    period: int | None = pydantic.Field(default=None, ge=2)
    lags: list[int] = pydantic.Field(default_factory=list)
    windows: list[int] = pydantic.Field(default_factory=list)
    calendar: list[str] = pydantic.Field(default_factory=list)
    targets: list[str] = pydantic.Field(default_factory=list)
    encoding: Literal["tfidf", "embedding"] = "tfidf"
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    query: str | None = None
    order: list[str | int] = pydantic.Field(default_factory=list)
    reference: str | None = None
    unlabeled: Literal["block", "ignore", "pseudo_label"] = "block"
    confidence: float = pydantic.Field(default=0.9, gt=0.5, lt=1.0)
    baseline: str | None = None
    comparator: Literal["frozen_rule", "selected_model"] = "frozen_rule"
    draft: str | None = None
    propensity: str | None = None
    action: str | None = None
    ingest: str | None = None

    @pydantic.field_validator("cutoff")
    @classmethod
    def moment(cls, value: str | None) -> str | None:
        """Checks that the prediction time is an ISO 8601 date or time.

        Args:
            value: The declared prediction time, or None.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If it is not ISO 8601 text (`fromisoformat` names
                the text); pydantic reports it against `cutoff`.
        """
        if value is not None:
            datetime.datetime.fromisoformat(value)
        return value


class Validation(Section):
    """How data is partitioned for model selection and final testing.

    Attributes:
        strategy: Validation protocol. `temporal` uses expanding training
            windows; `rolling` slides a fixed-size training window forward
            (see `window` and `horizon`); `grouped_temporal`
            keeps each `data.group` group whole and orders groups by
            their first `data.time` value; `spatial_block` keeps
            square blocks of space whole, finding the coordinate columns by
            name (x/y, longitude/latitude, lon/lat, lng/lat, long/lat,
            easting/northing; case ignored).
        test: Share of rows locked away for the final test.
        folds: Number of validation folds.
        seed: Random seed.
        embargo: Rows dropped between training and validation windows
            so serial dependence cannot leak across the boundary.
        horizon: Rolling only: rows in each validation window.
        window: Rolling only: rows in each training window (None keeps
            every earlier row, an expanding window).
        entities: Temporal and rolling only, with `data.group`: whom
            the model will predict for. `known` (the default) forecasts the
            entities it was trained on, so an entity's past trains and its
            future is held out; `unseen` predicts new entities, so every
            entity sits wholly on one side of each split.
    """

    vocabulary: ClassVar[dict[str, str]] = {
        "test_fraction": "test",
        "embargo_rows": "embargo",
        "horizon_rows": "rolling.horizon",
        "window_rows": "rolling.window",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    strategy: Literal[
        "auto",
        "stratified",
        "stratified_events",
        "multilabel_stratified",
        "treatment_stratified",
        "random",
        "group",
        "temporal",
        "rolling",
        "grouped_temporal",
        "spatial_block",
    ] = "auto"
    test: float = pydantic.Field(default=0.20, gt=0, lt=1)
    folds: int = pydantic.Field(default=5, ge=2)
    seed: int = 42
    embargo: int = pydantic.Field(default=0, ge=0)
    horizon: int | None = pydantic.Field(default=None, ge=1)
    window: int | None = pydantic.Field(default=None, ge=1)
    entities: Literal["known", "unseen"] = "known"


class Resources(Section):
    """Compute limits for a run (time in seconds, memory in GB)."""

    vocabulary: ClassVar[dict[str, str]] = {
        "time_budget_seconds": "budget",
        "memory_limit_gb": "limits.memory",
        "cpu_limit": "limits.cpu",
        "cluster_address": "cluster",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    budget: int = pydantic.Field(default=1800, gt=0)
    memory: float = pydantic.Field(default=8.0, gt=0)
    cpu: int | None = pydantic.Field(default=None, ge=1)
    workers: int = pydantic.Field(default=1, ge=1)
    executor: Literal["process", "ray"] = "process"
    cluster: str | None = None
    gpu: Literal["auto", "disabled", "required"] = "auto"
    enforcement: Literal["hard", "cooperative"] = "hard"


class Search(Section):
    """Hyperparameter search settings (disabled when `leaders` is 0)."""

    vocabulary: ClassVar[dict[str, str]] = {
        "top_models": "leaders",
        "configs_per_model": "configurations",
        "prune_fraction": "discard",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    leaders: int = pydantic.Field(default=2, ge=0)
    configurations: int = pydantic.Field(default=6, ge=1)
    optimizer: Literal["random", "grid", "optuna"] = "random"
    discard: float = pydantic.Field(default=0.5, ge=0, lt=1)
    pruning: Literal["halving", "hyperband"] = "halving"
    eta: int = pydantic.Field(default=3, ge=2)


class Strategies(Section):
    """Which data strategies to evaluate (imbalance and feature variants)."""

    vocabulary: ClassVar[dict[str, str]] = {"top_models": "leaders"}
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    names: list[str] = pydantic.Field(
        default_factory=lambda: [
            "class_weight",
            "random_oversample",
            "random_undersample",
            "smote",
            "borderline_smote",
            "adasyn",
            "calibrated",
            "log_skewed",
            "interactions",
            "construct_features",
            "select_features",
            "missing_indicators",
            "iterative_imputation",
            "target_transform",
            "target_encoding",
            "rare_target_weighting",
        ]
    )
    leaders: int = pydantic.Field(default=2, ge=0)


class Stacking(records.Schema):
    """Stacking ensemble settings (disabled when `size` < 2)."""

    size: int = pydantic.Field(default=3, ge=0)


class Selection(Section):
    """How the winning model is chosen and which constraints it must meet.

    Attributes:
        maximize: Metric to optimize (the project's `metric`; setting both
            to different values is an error).
        size: Largest allowed serialized size.
        latency: Largest allowed p95 single-row latency.
        headroom: Multiplier applied to the p95 latency measured
            on this machine before it is compared with the limit, to account
            for slower serving hardware.
        depth: How many ranked candidates are measured.
        tiebreaker: How candidates with indistinguishable scores are
            ordered: `simpler_model` (cheaper model family, default
            strategy) or `lower_variance` (steadier across folds).
        tolerance: Absolute score difference regarded as a tie.
        uncertainty: `one_standard_error` also treats every candidate within
            one standard error of the best mean score as tied, so noise is
            not mistaken for a real difference. `bayesian` compares paired
            fold scores and treats a candidate as tied with the best unless
            the best is better with at least `credibility`
            probability (beyond a region of practical equivalence `rope`).
        credibility: Probability the best candidate must reach to be
            declared better than another.
        rope: Half-width, in metric units, of the region in which two
            candidates count as equivalent.
        replicates: Bootstrap refits of the selected model used
            to split its error into bias and variance (0 turns it off;
            regression and classification only).
        repeats: Repeats for the sensitivity report on the selected
            model: spread of the score over training seeds, bootstrap
            resamples and splits, and its decay under added input noise
            (0 turns it off; regression and classification only).
        pareto: Measure the top candidates' size and latency, report the
            score / latency / size Pareto front, and pick, among candidates
            within `slack` of the best score, the fastest.
        slack: Score gap (in the metric's units) that is accepted
            for a faster or smaller model.
        nested: Also estimate how optimistic the winning score is by
            repeating the configuration search inside each outer fold (random
            and stratified validation only; costs several extra fits).
        weighted: With a `data.weight`, score validation folds with
            the weights so selection agrees with the weighted test metrics
            (metrics that cannot take weights stay unweighted).
    """

    vocabulary: ClassVar[dict[str, str]] = {
        "max_model_mb": "size",
        "max_p95_latency_ms": "latency",
        "latency_safety_factor": "headroom",
        "max_candidates_checked": "depth",
        "tie_breaker": "tiebreaker",
        "tie_tolerance": "tolerance",
        "bayesian_confidence": "credibility",
        "nested_cv": "nested",
        "bias_variance_replicates": "replicates",
        "sensitivity_repeats": "repeats",
        "pareto_tolerance": "slack",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    maximize: str | None = None
    size: float | None = pydantic.Field(default=None, gt=0)
    latency: float | None = pydantic.Field(default=None, gt=0)
    headroom: float = pydantic.Field(default=1.0, ge=1.0)
    depth: int = pydantic.Field(default=10, ge=1)
    tiebreaker: Literal["simpler_model", "lower_variance"] = "simpler_model"
    tolerance: float = pydantic.Field(default=0.0, ge=0.0)
    uncertainty: Literal["none", "one_standard_error", "bayesian"] = "none"
    credibility: float = pydantic.Field(default=0.95, gt=0.5, lt=1.0)
    rope: float = pydantic.Field(default=0.0, ge=0.0)
    weighted: bool = True
    nested: bool = False
    replicates: int = pydantic.Field(default=0, ge=0)
    repeats: int = pydantic.Field(default=0, ge=0)
    pareto: bool = False
    slack: float = pydantic.Field(default=0.0, ge=0.0)


class Candidates(Section):
    """Which model families may be considered.

    Attributes:
        models: Model names that must not run.
        families: Model families that must not run (for example
            `deep_learning`, `boosting`).
        experimental: Explicitly opt-in model names that are not part
            of automatic beta search. Their experimental capability status is
            still preserved in the execution plan and release evidence. Built-in
            experimental names currently include torch_ft_transformer and
            torch_jepa; both require the deeplearning extra and remain
            tabular-only.
    """

    vocabulary: ClassVar[dict[str, str]] = {
        "exclude_models": "exclude.models",
        "exclude_families": "exclude.families",
        "experimental_models": "experimental",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    models: list[str] = pydantic.Field(default_factory=list)
    families: list[str] = pydantic.Field(default_factory=list)
    experimental: list[str] = pydantic.Field(default_factory=list)


class Threshold(Section):
    """How binary probabilities become decisions (threshold optimization)."""

    vocabulary: ClassVar[dict[str, str]] = {
        "threshold_objective": "objective",
        "false_positive_cost": "costs.fp",
        "false_negative_cost": "costs.fn",
    }
    former: ClassVar[dict[str, str]] = succeed(
        vocabulary,
        {"false_positive_cost": "alarm", "false_negative_cost": "miss"},
    )
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    objective: Literal[
        "none", "f1", "accuracy", "balanced_accuracy", "cost"
    ] = "none"
    alarm: float = pydantic.Field(default=1.0, gt=0)
    miss: float = pydantic.Field(default=1.0, gt=0)


class Parity(Section):
    """Optional reduction of outcome gaps between groups.

    Attributes:
        mitigation: `none` only reports gaps; `group_thresholds` gives each
            group of a sensitive column its own probability threshold when
            that closes the gap without costing too much accuracy (binary
            tasks). The decision and its evidence are always recorded.
            `reweighing` instead weights the development rows (never the
            locked ones) so group and label are independent in training,
            for binary, multiclass and regression tasks (a continuous
            outcome is balanced by its equal-count bins); it cannot be
            combined with `data.weight`.
        criterion: Gap to close: `demographic_parity` (equal selection
            rates) or `equal_opportunity` (equal true-positive rates).
        column: Sensitive column to mitigate on; defaults to the first of
            `data.sensitive`.
        trigger: Smallest gap worth acting on.
        reduction: Share of the gap the thresholds must remove.
        cost: Most accuracy that may be given up.
    """

    vocabulary: ClassVar[dict[str, str]] = {
        "trigger_gap": "trigger",
        "min_reduction": "reduction",
        "max_accuracy_cost": "cost",
    }
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    mitigation: Literal["none", "group_thresholds", "reweighing"] = "none"
    criterion: Literal["demographic_parity", "equal_opportunity"] = (
        "demographic_parity"
    )
    column: str | None = None
    trigger: float = pydantic.Field(default=0.05, ge=0.0, lt=1.0)
    reduction: float = pydantic.Field(default=0.5, gt=0.0, le=1.0)
    cost: float = pydantic.Field(default=0.03, ge=0.0, lt=1.0)


class Problem(Section):
    """What the model is for, so the result can be judged against it.

    Attributes:
        decision: The decision the predictions will inform.
        population: Who or what the predictions are about.
        criteria: Metric name to the score that must be reached on
            the locked rows (a floor for higher-is-better metrics, a
            ceiling for lower-is-better ones).
    """

    vocabulary: ClassVar[dict[str, str]] = {"success_criteria": "criteria"}
    former: ClassVar[dict[str, str]] = succeed(vocabulary)
    spelling: ClassVar[records.Migration] = spell(vocabulary, former)

    decision: str = ""
    population: str = ""
    criteria: dict[str, float] = pydantic.Field(default_factory=dict)
