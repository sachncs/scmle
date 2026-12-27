"""Candidate pipelines: preprocessing and estimator as one unit.

Everything is a single scikit-learn `Pipeline`, so cross-validation clones
and refits the whole thing per fold (fold-local fitting) and inference reuses
the identical fitted graph.
"""

import abc
from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import cast
from typing import ClassVar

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

logger = logging.getLogger(__name__)

Featuriser = Callable[[data.Blueprint, data.Preprocessing], Any]
"""Builds the unfitted featuriser of a feature plan under its switches:
`Layout.build` for a table, a data kind's `featurise` in a run."""

SPARSE_THRESHOLD = 0.3
# HistGradientBoosting bins a native categorical into at most `max_bins`
# (default 255) bins, one per level, and refuses a column with more levels.
# Integer codes are therefore capped at 255 levels: the 254 most frequent
# keep their own code and the rest share one infrequent code, which the
# fitted encoder records in `infrequent_categories_`.
NATIVE_LEVELS = 255


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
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

    @staticmethod
    def suffix(transformer: Any, names: Any) -> numpy.ndarray:  # noqa: ARG004 -- scikit-learn's feature_names_out signature
        """Names the overflow encoding `<column>__target`.

        Args:
            transformer: The naming step.
            names: Names out of the target encoder (`<column>_<class>` for
                more than two classes).

        Returns:
            Each name with the `__target` suffix, apart from the native codes
            of the same column.
        """
        return numpy.asarray(
            [f"{name}__target" for name in names], dtype=object
        )

    @classmethod
    def block(cls, special: tuple[str, ...]) -> tuple[str, Any, "Overflow"]:
        """The column-transformer block that target-encodes overflowing columns.

        Args:
            special: The high-cardinality columns.

        Returns:
            The block's name, its cross-fitted target-encoding pipeline
            (named by `suffix`) and the selector of the overflowing columns.
        """
        encoder = cast(
            "pipeline.Pipeline",
            columns.Categorical().compress("target"),
        )
        named = preprocessing.FunctionTransformer(feature_names_out=cls.suffix)
        steps = [*encoder.steps, ("name", named)]
        return "overflow", pipeline.Pipeline(steps), cls(names=special)


class Cardinality(abc.ABC):
    """How the high-cardinality categorical columns are encoded.

    Each subclass is one value of `data.Preprocessing.cardinality`.

    Attributes:
        name: The configured name of the encoding.
        members: Each registered encoding name to its class.
    """

    name: ClassVar[str]
    members: ClassVar[dict[str, type["Cardinality"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its encoding name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Cardinality.members[cls.name] = cls

    @classmethod
    def pick(cls, name: str) -> "Cardinality":
        """The encoding a preprocessing switch names.

        Args:
            name: `onehot`, `ordinal` or `target`.

        Returns:
            An instance of the encoding registered under `name`.

        Raises:
            ConfigError: If no encoding is registered under `name`.
        """
        found = cls.members.get(name)
        if found is None:
            logger.debug("unknown high-cardinality encoding %r refused", name)
            raise errors.ConfigError(
                f"unknown high-cardinality encoding {name!r}; expected one "
                f"of {sorted(cls.members)}"
            )
        return found()

    def special(self, plan: data.Blueprint) -> tuple[str, ...]:
        """Columns that get a special encoder instead of one-hot encoding.

        They are placed first in the transformed matrix, so their positions
        are `0..len-1`, which native-categorical estimators can be told
        about.

        Args:
            plan: Feature plan with the categorical and high-cardinality
                columns.

        Returns:
            The high-cardinality categorical columns, in plan order.
        """
        return tuple(c for c in plan.categorical if c in plan.cardinal)

    @abc.abstractmethod
    def encoder(self) -> pipeline.Pipeline | None:
        """Encoder for the high-cardinality columns.

        Returns:
            An unfitted encoder pipeline, or None for one-hot.
        """

    def overflow(
        self,
        special: tuple[str, ...],  # noqa: ARG002 -- overridden by Ordinal
    ) -> list[tuple[str, Any, Any]]:  # handled: only integer codes overflow
        """The blocks that encode the levels past the native code limit.

        Args:
            special: The high-cardinality columns.

        Returns:
            The column-transformer blocks, unmasked; none by default.
        """
        return []

    def nominals(
        self,
        adapter: models.Model,  # noqa: ARG002 -- overridden by Ordinal
        special: tuple[str, ...],  # noqa: ARG002 -- overridden by Ordinal
    ) -> dict[str, Any]:  # handled: no native categoricals unless integer-coded
        """Estimator parameters marking the special columns as categories.

        Args:
            adapter: Model family that reads the encoded matrix.
            special: The high-cardinality columns.

        Returns:
            The parameters; none by default.
        """
        return {}


class Onehot(Cardinality):
    """Plain one-hot encoding: no column is special."""

    name = "onehot"

    def special(
        self,
        plan: data.Blueprint,  # noqa: ARG002 -- one-hot isolates nothing
    ) -> tuple[str, ...]:  # handled: one-hot isolates no column
        """No column gets a special encoder under one-hot encoding.

        Args:
            plan: Unused.

        Returns:
            An empty tuple.
        """
        return ()

    def encoder(self) -> pipeline.Pipeline | None:  # handled: plain one-hot
        """One-hot needs no special encoder.

        Returns:
            None.
        """
        return None


class Target(Cardinality):
    """Smoothed, cross-fitted target encoding."""

    name = "target"

    def encoder(self) -> pipeline.Pipeline | None:
        """The cross-fitted target encoder.

        Returns:
            An unfitted target-encoding pipeline.
        """
        return columns.Categorical().compress(self.name)


class Ordinal(Cardinality):
    """Integer codes for estimators that treat them as native categories."""

    name = "ordinal"

    def encoder(self) -> pipeline.Pipeline | None:
        """Integer codes, capped at `NATIVE_LEVELS`.

        A column with more levels than the estimator accepts pools its
        rarest levels instead of failing the fit.

        Returns:
            An unfitted ordinal-encoding pipeline.
        """
        return columns.Categorical().encode(
            preprocessing.OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                max_categories=NATIVE_LEVELS,
            )
        )

    def overflow(self, special: tuple[str, ...]) -> list[tuple[str, Any, Any]]:
        """The target-encoding block for columns past `NATIVE_LEVELS`.

        Args:
            special: The high-cardinality columns.

        Returns:
            One `Overflow.block` when there are special columns, else none.
        """
        return [Overflow.block(special)] if special else []

    def nominals(
        self, adapter: models.Model, special: tuple[str, ...]
    ) -> dict[str, Any]:
        """Marks the leading integer-coded columns as native categories.

        Args:
            adapter: Model family that reads the encoded matrix.
            special: The high-cardinality columns.

        Returns:
            The adapter's native-categorical parameters for positions
            `0..len(special)-1`, or none without special columns.
        """
        if not special:
            return {}
        return dict(adapter.nominals(list(range(len(special)))))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """The column transformer of a feature plan and its encoded layout.

    Attributes:
        plan: Feature columns grouped by kind.
    """

    plan: data.Blueprint

    def build(self, options: data.Preprocessing) -> compose.ColumnTransformer:
        """Builds the column transformer for the plan.

        Args:
            options: Preprocessing switches.

        Returns:
            An unfitted transformer that drops every non-feature column.

        Raises:
            ConfigError: If `options.cardinality` names no encoding.
        """
        plan = self.plan
        cardinality = Cardinality.pick(options.cardinality)
        parts: list[tuple[str, Any, Any]] = []
        special = cardinality.special(plan)
        if special:
            encoder = self.mask(cardinality.encoder())
            parts.append(("high_cardinality", encoder, list(special)))
        for kind in columns.Family.kinds:
            selected = [c for c in plan.pick(kind.name) if c not in special]
            if not selected:
                continue
            flagged = self.partition(selected)[0]
            for name, chosen, switches in kind.blocks(
                selected, options, flagged
            ):
                transformer = kind.transformer(switches)
                if kind.masked:
                    transformer = self.mask(transformer)
                if chosen and transformer is not None:
                    parts.append((name, transformer, chosen))
        if options.construct:
            parts.append(
                (
                    "constructed",
                    columns.Quantitative().transformer(options),
                    compose.make_column_selector(
                        pattern=f"^{selection.PREFIX}"
                    ),
                )
            )
        parts.extend(
            (name, self.mask(encoder), chooser)
            for name, encoder, chooser in cardinality.overflow(special)
        )
        return compose.ColumnTransformer(
            parts,
            remainder="drop",
            verbose_feature_names_out=False,
            sparse_threshold=SPARSE_THRESHOLD if options.sparse else 0.0,
        )

    @staticmethod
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

    def partition(self, selected: list[str]) -> tuple[list[str], list[str]]:
        """Numeric columns whose gaps are informative, and the rest.

        Without a missingness report every column gets indicators.

        Args:
            selected: The numeric columns to split.

        Returns:
            A pair `(flagged, rest)`: the columns whose gaps are informative
            (all of them if the plan's `informative` is None, as without a
            missingness report) and the remaining columns, each in the order
            of `selected`.
        """
        if self.plan.informative is None:
            return list(selected), []
        flagged = [c for c in selected if c in self.plan.informative]
        return flagged, [c for c in selected if c not in flagged]

    def monotonicity(self, offset: int) -> tuple[int, ...]:
        """Monotonic signs for the leading columns of the encoded matrix.

        The encoded matrix starts with the specially encoded high-cardinality
        columns (`offset` of them, one column each), then the numeric
        features in plan order; later columns are unconstrained. The method
        only builds the sign vector from that assumed layout and does not
        inspect the fitted matrix, so it does not follow a reordering of the
        numeric columns or the removal of columns after encoding.

        Args:
            offset: Number of specially encoded high-cardinality columns.

        Returns:
            `offset` zeros followed by the sign of each numeric column (+1, -1
            or 0 where none is declared).
        """
        return (0,) * offset + tuple(
            self.plan.monotonic.get(column, 0) for column in self.plan.numeric
        )

    def misalignment(self, select: bool, missing: str) -> str | None:
        """Why the monotonic signs cannot follow the encoded numeric columns.

        Args:
            select: Whether the sparse column selector follows the encoder.
            missing: The numeric missing-value strategy.

        Returns:
            A reason when the encoded matrix would not hold the numeric
            columns in plan order, or None when the sign vector lines up.
        """
        if not self.plan.monotonic:
            return None
        if select:
            return "feature selection drops columns the signs are indexed by"
        if missing == "indicator":
            flagged, rest = self.partition(list(self.plan.numeric))
            if flagged and rest:
                return (
                    "missing indicators move the flagged numeric columns "
                    "ahead of the others"
                )
        return None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """Builds the candidate pipelines of a feature plan.

    Attributes:
        plan: Feature columns grouped by kind.
    """

    plan: data.Blueprint

    def default(self, adapter: models.Model) -> data.Preprocessing:
        """Preprocessing switches implied by an adapter's capabilities.

        Scaling for models that benefit from it, no imputation for models
        that handle missing values, sparse one-hot output for sparse-capable
        models on high-cardinality data, and integer-coded native
        categoricals where the adapter supports them.

        Args:
            adapter: Model family whose capabilities decide the switches.

        Returns:
            The preprocessing options for the adapter.
        """
        plan = self.plan
        caps = adapter.capabilities
        native = bool(
            plan.cardinal and caps.categorical and adapter.nominals([0])
        )
        return data.Preprocessing(
            scale=caps.scaling,
            impute=not caps.missing,
            cardinality=Ordinal.name if native else Onehot.name,
            sparse=caps.sparse and bool(plan.cardinal),
            encoding=plan.encoding,
            model=plan.embedder,
        )

    def featuriser(
        self, options: data.Preprocessing, featurise: Featuriser | None
    ) -> Any:
        """Builds the unfitted featuriser of the plan.

        Args:
            options: Preprocessing switches.
            featurise: Builds the featuriser; `Layout.build` when None.

        Returns:
            The unfitted featuriser.
        """
        if featurise is None:
            return Layout(plan=self.plan).build(options)
        return featurise(self.plan, options)

    def frontend(
        self, options: data.Preprocessing, featurise: Featuriser | None = None
    ) -> Any:
        """Builds the preprocessing front end, with the feature graph if any.

        Args:
            options: Preprocessing switches.
            featurise: Builds the featuriser; `Layout.build` by default.

        Returns:
            The column transformer, or a pipeline of graph transformer
            followed by the column transformer when features are derived.
        """
        preprocessor = self.featuriser(options, featurise)
        if not self.plan.derived:
            return preprocessor
        return pipeline.Pipeline(
            [
                ("graph", feature_graph.Transformer(self.plan.derived)),
                ("prep", preprocessor),
            ]
        )

    def weigh(self, model: Any, seed: int) -> Any:
        """Wraps a model so that it reads the plan's weight column.

        Args:
            model: The pipeline or estimator.
            seed: Random seed forwarded to the wrapper.

        Returns:
            The weighted model, or `model` itself when the plan has no weight
            column.
        """
        if self.plan.weight:
            return weighting.Reweighter.of(model, self.plan.weight, seed)
        return model

    def preprocess(
        self,
        options: data.Preprocessing,
        task: tasks.Task,
        seed: int,
        featurise: Featuriser | None = None,
    ) -> list[tuple[str, Any]]:
        """Lists the steps that come before the estimator.

        Args:
            options: Preprocessing switches.
            task: Resolved task type.
            seed: Random seed forwarded to the selector.
            featurise: Builds the featuriser; `Layout.build` by default.

        Returns:
            The graph, construction, preprocessing and selection steps that
            the plan and the options call for, in that order.
        """
        plan = self.plan
        steps: list[tuple[str, Any]] = []
        if plan.derived:
            steps.append(("graph", feature_graph.Transformer(plan.derived)))
        if options.construct:
            steps.append(
                ("construct", selection.Constructor(tuple(plan.numeric)))
            )
        steps.append(("prep", self.featuriser(options, featurise)))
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

    def wrap(self, built: Any, task: tasks.Task) -> Any:
        """Wraps a pipeline in the estimators the plan's columns call for.

        Args:
            built: The pipeline.
            task: Resolved task type.

        Returns:
            The pipeline wrapped for survival events, forecasting or several
            targets, then for treatment and query columns, when the plan has
            them.
        """
        plan = self.plan
        if plan.event:
            built = scmle.preparation.survival.Estimator(built, plan.event)
        built = scmle.preparation.multitarget.Multitarget.wrap(
            built, plan, task
        )
        if plan.treatment:
            built = scmle.preparation.uplift.Estimator(built, plan.treatment)
        if plan.query:
            built = scmle.preparation.ranking.Ranker(built, plan.query)
        return built

    def constrain(
        self, estimator: Any, adapter: models.Model, special: tuple[str, ...]
    ) -> Any:
        """Wraps an estimator in the plan's monotonic constraints.

        Args:
            estimator: The unfitted estimator.
            adapter: Model family whose parameter takes the signs.
            special: The specially encoded high-cardinality columns, which
                lead the encoded matrix unconstrained.

        Returns:
            The constrained estimator, or `estimator` itself when the plan
            declares no monotonic sign.
        """
        if not self.plan.monotonic:
            return estimator
        return wrappers.Monotone.wrap(
            cast("base.BaseEstimator", estimator),
            adapter.param or "",
            Layout(plan=self.plan).monotonicity(len(special)),
        )

    def instantiate(
        self,
        adapter: models.Model,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
        options: data.Preprocessing | None = None,
        featurise: Featuriser | None = None,
    ) -> Any:
        """Builds a complete, independently evaluable candidate pipeline.

        Args:
            adapter: Model family to place after preprocessing.
            task: Resolved task type.
            seed: Random seed forwarded to the estimator.
            params: Hyperparameter overrides for the estimator.
            options: Preprocessing switches; by default `default`.
            featurise: Builds the featuriser of the plan, the data kind's
                (`kinds.Kind.featurise`); `Layout.build` by default.

        Returns:
            An unfitted pipeline of preprocessing followed by the estimator.

        Raises:
            ConfigError: If the plan's monotonic constraints cannot apply to
                the layout the preprocessing produces, or the options name
                no high-cardinality encoding.
        """
        plan = self.plan
        if plan.levels:
            params = {**(params or {}), "levels": plan.levels}
        if plan.treatment:
            params = {**(params or {}), "classify": plan.binary}
        # The family may assemble its own pipeline; the dummy family on a
        # forecast task is a last-value forecaster. None leaves it to this
        # class.
        assembled: Any
        if task is tasks.Task.FORECAST and adapter.name == "dummy":
            assembled = forecasters.Naive(None, plan.targets, plan.value or "")
        else:
            assembled = adapter.assemble(plan, task, seed, params)
        if assembled is not None:
            logger.debug("candidate %s assembled by its family", adapter.name)
            return self.weigh(assembled, seed)
        params = dict(params or {})
        if options is None:
            options = self.default(adapter)
        cardinality = Cardinality.pick(options.cardinality)
        special = cardinality.special(plan)
        params |= cardinality.nominals(adapter, special)
        steps = self.preprocess(options, task, seed, featurise)
        estimator = adapter.build(task, seed, params)
        problem = Layout(plan=plan).misalignment(
            options.select, options.missing
        )
        if problem:
            logger.debug("monotonic constraints refused: %s", problem)
            raise errors.ConfigError(
                f"monotonic constraints cannot apply: {problem}"
            )
        steps.append(("model", self.constrain(estimator, adapter, special)))
        built = self.wrap(pipeline.Pipeline(steps), task)
        logger.debug(
            "candidate %s for task %s: %d steps", adapter.name, task, len(steps)
        )
        return self.weigh(built, seed)
