"""Candidate pipelines: preprocessing and estimator as one unit.

Everything is a single scikit-learn `Pipeline`, so cross-validation clones
and refits the whole thing per fold (fold-local fitting) and inference reuses
the identical fitted graph.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
from typing import Any
from typing import cast

import numpy
import pandas
from sklearn import base
from sklearn import compose
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.data import feature_graph
from scmle.data.validation import columns
from scmle.preparation import anonymity
from scmle.preparation import forecasters
from scmle.preparation import selection
from scmle.preparation import weighting
from scmle.preparation import wrappers
import scmle.preparation.multitarget
import scmle.preparation.ranking
import scmle.preparation.survival
import scmle.preparation.uplift

Featuriser = Callable[[data.Blueprint, data.Preprocessing], Any]
"""Builds the unfitted featuriser of a feature plan under its switches:
`build` for a table, a data kind's `featurise` in a run."""

SPARSE_THRESHOLD = 0.3
# HistGradientBoosting bins a native categorical into at most `max_bins`
# (default 255) bins, one per level, and refuses a column with more levels.
# Integer codes are therefore capped at 255 levels: the 254 most frequent
# keep their own code and the rest share one infrequent code, which the
# fitted encoder records in `infrequent_categories_`.
NATIVE_LEVELS = 255


@dataclasses.dataclass(frozen=True)
class Overflow:
    """The high-cardinality columns with more levels than native codes hold.

    Integer codes pool every level past `NATIVE_LEVELS` into one code, so a
    column with more levels would silently lose the target signal of its
    tail. Each such column also gets scikit-learn's `TargetEncoder`, chosen
    over the alternatives because:

    * ordinal codes beyond `NATIVE_LEVELS` cannot be native categories, and
      as plain numbers they impose an order the levels do not have;
    * frequency encoding merges every pair of levels of equal count and
      carries no information about the target;
    * target encoding keeps one number per level, its empirical-Bayes
      smoothing (`smooth="auto"`) shrinks a rare level toward the prior in
      proportion to its own variance, and the column transformer's fit
      cross-fits it (`cv` folds), so no training row's encoding has seen
      its own label.

    An instance is the column transformer's selector for that block: the
    transformer calls it on the rows it fits and keeps the chosen columns
    for every later transform. It is leakage-safe inside cross-validation:
    the whole pipeline is refitted per fold, so the choice and the
    statistics come from the training fold alone. The encoded columns are
    placed after every other block, so the positions of the native codes
    and of the numeric columns do not move. A column within `NATIVE_LEVELS`
    adds nothing.

    Attributes:
        names: The high-cardinality columns to choose from.
        levels: The native code limit; a column with more levels, counting
            missing as the one level its token fills, is chosen.
    """

    names: tuple[str, ...]
    levels: int = NATIVE_LEVELS

    def __call__(self, frame: pandas.DataFrame) -> list[str]:
        """Chooses the columns of the fitted rows that overflow.

        Args:
            frame: The rows the column transformer fits.

        Returns:
            The overflowing columns, in the order of `names`.
        """
        return [
            name
            for name in self.names
            if frame[name].nunique(dropna=False) > self.levels
        ]


def suffix(transformer: Any, names: Any) -> numpy.ndarray:  # noqa: ARG001 -- scikit-learn's feature_names_out signature
    """Names the overflow encoding `<column>__target`.

    Args:
        transformer: The naming step.
        names: Names out of the target encoder (`<column>_<class>` for more
            than two classes).

    Returns:
        Each name with the `__target` suffix, apart from the native codes
        of the same column.
    """
    return numpy.asarray([f"{name}__target" for name in names], dtype=object)


def overflow(special: tuple[str, ...]) -> tuple[str, Any, Overflow]:
    """The column-transformer block that target-encodes overflowing columns.

    Args:
        special: The high-cardinality columns.

    Returns:
        The block's name, its cross-fitted target-encoding pipeline (named
        by `suffix`) and the `Overflow` selector.
    """
    encoder = cast(
        "pipeline.Pipeline",
        columns.Categorical().high_cardinality_transformer("target"),
    )
    named = preprocessing.FunctionTransformer(feature_names_out=suffix)
    steps = [*encoder.steps, ("name", named)]
    return "overflow", pipeline.Pipeline(steps), Overflow(special)


def build(
    plan: data.Blueprint,
    options: data.Preprocessing,
) -> compose.ColumnTransformer:
    """Builds the column transformer for a feature plan.

    Args:
        plan: Feature columns grouped by kind.
        options: Preprocessing switches.

    Returns:
        An unfitted transformer that drops every non-feature column.
    """
    parts: list[tuple[str, Any, Any]] = []
    special = isolate(plan, options)
    if special:
        encoder = mask(encode(options.cardinality))
        parts.append(("high_cardinality", encoder, list(special)))
    for kind in columns.KINDS:
        selected = [c for c in plan.pick(kind.name) if c not in special]
        if not selected:
            continue
        kind_options = options
        if kind.name == "numeric" and options.missing == "indicator":
            flagged, selected = partition(plan, selected)
            if flagged:
                parts.append(
                    ("numeric_flagged", kind.transformer(options), flagged)
                )
            kind_options = dataclasses.replace(options, missing="median")
        transformer = kind.transformer(kind_options)
        if kind.name == "categorical":
            transformer = mask(transformer)
        if selected and transformer is not None:
            parts.append((kind.name, transformer, selected))
    if options.construct:
        parts.append(
            (
                "constructed",
                columns.Quantitative().transformer(options),
                compose.make_column_selector(pattern=f"^{selection.PREFIX}"),
            )
        )
    if special and options.cardinality == "ordinal":
        name, encoder, chooser = overflow(special)
        parts.append((name, mask(encoder), chooser))
    return compose.ColumnTransformer(
        parts,
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=SPARSE_THRESHOLD if options.sparse else 0.0,
    )


def mask(encoder: pipeline.Pipeline | None) -> pipeline.Pipeline | None:
    """Puts `anonymity.Mask` in front of a categorical encoder.

    Args:
        encoder: An unfitted encoder pipeline, or None for plain one-hot.

    Returns:
        The pipeline with a leading `mask` step, so no level seen in fewer
        than `artifacts.FLOOR` fitted rows is stored by name; None stays
        None.
    """
    if encoder is None:
        return None
    return pipeline.Pipeline([("mask", anonymity.Mask()), *encoder.steps])


def encode(encoding: str) -> pipeline.Pipeline | None:
    """Encoder for the high-cardinality columns.

    Integer codes for native categoricals are capped at `NATIVE_LEVELS`, so
    a column with more levels than the estimator accepts pools its rarest
    levels instead of failing the fit.

    Args:
        encoding: `ordinal` or `target`; anything else means one-hot.

    Returns:
        An unfitted encoder pipeline, or None for one-hot.
    """
    if encoding != "ordinal":
        return columns.Categorical().high_cardinality_transformer(encoding)
    return columns.Categorical().encode(
        preprocessing.OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            max_categories=NATIVE_LEVELS,
        )
    )


def partition(
    plan: data.Blueprint, selected: list[str]
) -> tuple[list[str], list[str]]:
    """Numeric columns whose gaps are informative, and the rest.

    Without a missingness report every column gets indicators.

    Args:
        plan: Feature plan; its `informative_missing` lists the flagged
            columns, or is None when no missingness report exists.
        selected: The numeric columns to split.

    Returns:
        A pair `(flagged, rest)`: the columns whose gaps are informative
        (all of them if there is no report) and the remaining columns, each
        in the order of `selected`.
    """
    if plan.informative_missing is None:
        return list(selected), []
    flagged = [c for c in selected if c in plan.informative_missing]
    return flagged, [c for c in selected if c not in flagged]


def monotonicity(plan: data.Blueprint, offset: int) -> tuple[int, ...]:
    """Monotonic signs for the leading columns of the encoded matrix.

    The encoded matrix starts with the specially encoded high-cardinality
    columns (`offset` of them, one column each), then the numeric features
    in plan order; later columns are unconstrained. The function only builds
    the sign vector from that assumed layout and does not inspect the fitted
    matrix, so it does not follow a reordering of the numeric columns or the
    removal of columns after encoding.

    Args:
        plan: Feature plan with the numeric columns and their monotonic
            signs.
        offset: Number of specially encoded high-cardinality columns.

    Returns:
        `offset` zeros followed by the sign of each numeric column (+1, -1
        or 0 where none is declared).
    """
    return (0,) * offset + tuple(
        plan.monotonic.get(column, 0) for column in plan.numeric
    )


def misalignment(
    plan: data.Blueprint, select: bool, missing: str
) -> str | None:
    """Why the monotonic signs cannot follow the encoded numeric columns.

    Args:
        plan: Feature plan with the numeric columns and their monotonic
            signs.
        select: Whether the sparse column selector follows the encoder.
        missing: The numeric missing-value strategy.

    Returns:
        A reason when the encoded matrix would not hold the numeric columns
        in plan order, or None when the sign vector lines up.
    """
    if not plan.monotonic:
        return None
    if select:
        return "feature selection drops columns the signs are indexed by"
    if missing == "indicator":
        flagged, rest = partition(plan, list(plan.numeric))
        if flagged and rest:
            return (
                "missing indicators move the flagged numeric columns ahead "
                "of the others"
            )
    return None


def isolate(
    plan: data.Blueprint,
    options: data.Preprocessing,
) -> tuple[str, ...]:
    """Columns that get a special encoder instead of one-hot encoding.

    They are placed first in the transformed matrix, so their positions are
    `0..len-1`, which native-categorical estimators can be told about.

    Args:
        plan: Feature plan with the categorical and high-cardinality columns.
        options: Preprocessing switches; with `onehot` encoding no column
            is special.

    Returns:
        The high-cardinality categorical columns, in plan order; empty with
        `onehot` encoding.
    """
    if options.cardinality == "onehot":
        return ()
    return tuple(c for c in plan.categorical if c in plan.cardinal)


def frontend(
    plan: data.Blueprint,
    options: data.Preprocessing,
    featurise: Featuriser | None = None,
) -> Any:
    """Builds the preprocessing front end, with the feature graph if any.

    Args:
        plan: Feature columns by kind (and row-wise graph nodes).
        options: Preprocessing switches.
        featurise: Builds the featuriser; `build` by default.

    Returns:
        The column transformer, or a pipeline of graph transformer followed
        by the column transformer when features are derived.
    """
    preprocessor = (featurise or build)(plan, options)
    if not plan.derived:
        return preprocessor
    return pipeline.Pipeline(
        [
            ("graph", feature_graph.Transformer(plan.derived)),
            ("prep", preprocessor),
        ]
    )


def default(plan: data.Blueprint, adapter: models.Model) -> data.Preprocessing:
    """Preprocessing switches implied by an adapter's capabilities.

    Scaling for models that benefit from it, no imputation for models that
    handle missing values, sparse one-hot output for sparse-capable models on
    high-cardinality data, and integer-coded native categoricals where the
    adapter supports them.

    Args:
        plan: Feature plan, used for its high-cardinality columns and text
            settings.
        adapter: Model family whose capabilities decide the switches.

    Returns:
        The preprocessing options for the adapter.
    """
    caps = adapter.capabilities
    native = bool(plan.cardinal and caps.categorical and adapter.nominals([0]))
    return data.Preprocessing(
        scale=caps.scaling,
        impute=not caps.missing,
        cardinality="ordinal" if native else "onehot",
        sparse=caps.sparse and bool(plan.cardinal),
        encoding=plan.text_encoding,
        model=plan.embedding_model,
    )


def weigh(model: Any, plan: data.Blueprint, seed: int) -> Any:
    """Wraps a model so that it reads the plan's weight column.

    Args:
        model: The pipeline or estimator.
        plan: Feature columns grouped by kind.
        seed: Random seed forwarded to the wrapper.

    Returns:
        The weighted model, or `model` itself when the plan has no weight
        column.
    """
    if plan.weight_column:
        return weighting.weighted(model, plan.weight_column, seed)
    return model


def preprocess(
    plan: data.Blueprint,
    options: data.Preprocessing,
    task: tasks.Task,
    seed: int,
    featurise: Featuriser | None = None,
) -> list[tuple[str, Any]]:
    """Lists the steps that come before the estimator.

    Args:
        plan: Feature columns grouped by kind.
        options: Preprocessing switches.
        task: Resolved task type.
        seed: Random seed forwarded to the selector.
        featurise: Builds the featuriser; `build` by default.

    Returns:
        The graph, construction, preprocessing and selection steps that the
        plan and the options call for, in that order.
    """
    steps: list[tuple[str, Any]] = []
    if plan.derived:
        steps.append(("graph", feature_graph.Transformer(plan.derived)))
    if options.construct:
        steps.append(("construct", selection.Constructor(tuple(plan.numeric))))
    steps.append(("prep", (featurise or build)(plan, options)))
    if options.select:
        steps.append(
            (
                "select",
                selection.Selector(
                    classification=task.classification, random_state=seed
                ),
            )
        )
    return steps


def wrap(built: Any, plan: data.Blueprint, task: tasks.Task) -> Any:
    """Wraps a pipeline in the estimators the plan's columns call for.

    Args:
        built: The pipeline.
        plan: Feature columns grouped by kind.
        task: Resolved task type.

    Returns:
        The pipeline wrapped for survival events, forecasting or several
        targets, then for treatment and query columns, when the plan has
        them.
    """
    if plan.event_column:
        built = scmle.preparation.survival.Estimator(built, plan.event_column)
    if task is tasks.Task.FORECAST:
        built = forecasters.Forecaster(
            built, plan.target_columns, plan.value_column or ""
        )
    elif plan.target_columns:
        kind = (
            scmle.preparation.multitarget.Multilabel
            if task is tasks.Task.MULTILABEL
            else scmle.preparation.multitarget.Multioutput
        )
        built = kind(built, plan.target_columns)
    if plan.treatment_column:
        built = scmle.preparation.uplift.Estimator(built, plan.treatment_column)
    if plan.query_column:
        built = scmle.preparation.ranking.Ranker(built, plan.query_column)
    return built


def instantiate(
    plan: data.Blueprint,
    adapter: models.Model,
    task: tasks.Task,
    seed: int,
    params: Mapping[str, Any] | None = None,
    options: data.Preprocessing | None = None,
    featurise: Featuriser | None = None,
) -> Any:
    """Builds a complete, independently evaluable candidate pipeline.

    Args:
        plan: Feature columns grouped by kind.
        adapter: Model family to place after preprocessing.
        task: Resolved task type.
        seed: Random seed forwarded to the estimator.
        params: Hyperparameter overrides for the estimator.
        options: Preprocessing switches; by default `default`.
        featurise: Builds the featuriser of the plan, the data kind's
            (`kinds.Kind.featurise`); `build` by default.

    Returns:
        An unfitted pipeline of preprocessing followed by the estimator.

    Raises:
        ConfigError: If the plan's monotonic constraints cannot apply to the
            layout the preprocessing produces.
    """
    if plan.ordinal_levels:
        params = {**(params or {}), "levels": plan.ordinal_levels}
    if plan.treatment_column:
        params = {**(params or {}), "classify": plan.binary_outcome}
    # The family may assemble its own pipeline; the dummy family on a
    # forecast task is a last-value forecaster. None leaves it to this module.
    assembled: Any
    if task is tasks.Task.FORECAST and adapter.name == "dummy":
        assembled = forecasters.Naive(
            None, plan.target_columns, plan.value_column or ""
        )
    else:
        assembled = adapter.assemble(plan, task, seed, params)
    if assembled is not None:
        return weigh(assembled, plan, seed)
    params = dict(params or {})
    if options is None:
        options = default(plan, adapter)
    special = isolate(plan, options)
    if options.cardinality == "ordinal" and special:
        params |= adapter.nominals(list(range(len(special))))
    steps = preprocess(plan, options, task, seed, featurise)
    estimator = adapter.build(task, seed, params)
    problem = misalignment(plan, options.select, options.missing)
    if problem:
        raise errors.ConfigError(
            f"monotonic constraints cannot apply: {problem}"
        )
    if plan.monotonic:
        kind = (
            wrappers.MonotoneClassifier
            if base.is_classifier(estimator)
            else wrappers.MonotoneRegressor
        )
        estimator = kind(
            cast("base.BaseEstimator", estimator),
            adapter.param or "",
            monotonicity(plan, len(special)),
        )
    steps.append(("model", estimator))
    built = wrap(pipeline.Pipeline(steps), plan, task)
    return weigh(built, plan, seed)
