"""The declared feature grammar: windows, sources, routes and proposals.

Proposals are made from the declared sources, nests and windows alone,
before any row is read, so the family size is fixed in advance.
"""

from collections.abc import Collection
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest.synthesize import evaluation
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

WINDOWS_DAYS = (7.0, 30.0, 90.0)


NESTED_INNER = (evaluation.COUNT, evaluation.SUM, evaluation.MEAN)


NESTED_OUTER = (evaluation.MEAN, evaluation.MAX, evaluation.SUM)


CHILD = "child"


PARENT = "parent"


AGGREGATE = "aggregate"


LOOKUP = "lookup"


NESTED = "nested"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A related table and how the target rows reach it.

    Attributes:
        view: The as-of view of the table; the only way to read it.
        anchor: Column of the target frame joined to `view.key`.
        role: `child` (one-to-many, aggregated) or `parent` (many-to-one
            lookup of the latest visible version).
    """

    view: asof_view.View
    anchor: str
    role: str = CHILD

    def __post_init__(self) -> None:
        """Validates the role.

        Raises:
            InputError: If `role` is neither `child` nor `parent`.
        """
        if self.role not in (CHILD, PARENT):
            logger.debug("refused a source with an unknown role")
            raise errors.InputError("role must be child or parent")

    def sift(self) -> tuple[list[str], list[str]]:
        """Finds the value columns of the source, excluding structure.

        Key, time, reserved and identifier-like (`id`, `*_id`) columns are
        skipped.

        Returns:
            The numeric non-boolean columns and the other columns, each in
            table order.
        """
        view = self.view
        frame = view.reader()
        skip = {
            view.key,
            view.time,
            view.rule.recorded,
            *asof_view.RESERVED,
        }
        numeric, other = [], []
        for name in view.columns:
            lowered = name.lower()
            if name in skip or lowered == "id" or lowered.endswith("_id"):
                continue
            if pandas.api.types.is_numeric_dtype(frame[name]) and not (
                pandas.api.types.is_bool_dtype(frame[name])
            ):
                numeric.append(name)
            else:
                other.append(name)
        return numeric, other


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Nest:
    """A depth-2 route: target to `mid` rows, each to its `leaf` rows.

    Attributes:
        mid: The child table of the target.
        leaf: As-of view of the grandchild table, joined on its `key`.
        link: Column of the mid table the leaf rows link to.
    """

    mid: Source
    leaf: asof_view.View
    link: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Feature:
    """One feature of the grammar over one related table.

    A `Nested` feature is the depth-2 case.

    Attributes:
        name: Column name of the feature.
        kind: `aggregate` or `lookup`; `nested` on a `Nested` feature.
        source: Index into the sources (the mid table for `nested`).
        primitive: Primitive over the table (outer primitive for `nested`).
        value: Value column, or None for a value-free primitive.
        window: Window in days, or None for all visible rows.
        nest: Index into the nests; set only on a `Nested` feature.
        inner: Inner primitive; set only on a `Nested` feature.
        kinds: The kinds this class accepts.
    """

    kinds: ClassVar[tuple[str, ...]] = (AGGREGATE, LOOKUP)

    name: str
    kind: str = AGGREGATE
    source: int
    primitive: str
    value: str | None
    window: float | None
    nest: int | None = dataclasses.field(default=None, init=False)
    inner: str | None = dataclasses.field(default=None, init=False)

    def __post_init__(self) -> None:
        """Validates the kind.

        Raises:
            InputError: If `kind` is not one this class accepts.
        """
        if self.kind not in self.kinds:
            logger.debug("refused a feature of a kind its class does not take")
            raise errors.InputError(
                f"{type(self).__name__} kind must be one of {self.kinds}"
            )

    @staticmethod
    def caption(window: float | None) -> str:
        """Writes a window as text for feature names.

        Args:
            window: Window in days, or None for all visible rows.

        Returns:
            `all` for None, otherwise the days followed by `d`, e.g. `30d`.
        """
        return "all" if window is None else f"{window:g}d"

    def expression(self) -> str:
        """Writes the feature as text, for the manifest.

        Returns:
            The primitive, value column and window as a readable expression.
        """
        return (
            f"{self.primitive}({self.value or '*'}) over "
            f"{self.caption(self.window)}"
        )

    def views(self, context: evaluation.Context) -> list[asof_view.View]:
        """Lists the views the feature reads.

        Args:
            context: The cases and routes the feature is evaluated over.

        Returns:
            The view of its source table.
        """
        return [context.sources[self.source].view]

    def describe(
        self, context: evaluation.Context
    ) -> tuple[dict[str, Any], list[asof_view.View], qualification.Tier]:
        """Opens the manifest record of the proposal, before any gate.

        Args:
            context: The cases and routes the feature is evaluated over.

        Returns:
            The record (not kept, no reason yet), the views the feature
            reads and the weakest tier among them.
        """
        views = self.views(context)
        tier = asof_view.Timing.weakest([v.tier for v in views])
        return (
            {
                "name": self.name,
                "kind": self.kind,
                "expression": self.expression(),
                "tables": [v.name for v in views],
                "cutoff_rule": f"known_time <= moment - {context.lag:g}d",
                "as_of": [v.evidence() for v in views],
                "tier": tier.value,
                "kept": False,
                "dropped": "",
            },
            views,
            tier,
        )

    def obstacle(
        self, primitives: Collection[str], tables: Sequence[object | None]
    ) -> str | None:
        """Why the relational engine cannot recompute the feature.

        Args:
            primitives: The primitives the engine computes.
            tables: The engine's declaration of each source, None for one
                whose time rule it has no like of.

        Returns:
            The reason, or None when the engine computes the same feature.
        """
        if self.primitive not in primitives:
            return f"the engine has no {self.primitive}"
        if tables[self.source] is None:
            return "the engine has no time rule like its view's"
        return None

    def evaluate(self, context: evaluation.Context) -> pandas.Series:
        """Computes the feature for every target row.

        Args:
            context: The cases and routes the feature is evaluated over.

        Returns:
            The feature values, one per target row in order.
        """
        return evaluation.Primitive.named(self.primitive).fold(
            context.visible(self.source), self.value, self.window, context.count
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Nested(Feature):
    """A depth-2 feature: an outer primitive of per-row inner aggregates.

    Attributes:
        nest: Index into the nests.
        inner: Inner primitive over the leaf rows of each mid row.
    """

    kinds: ClassVar[tuple[str, ...]] = (NESTED,)

    kind: str = dataclasses.field(default=NESTED, init=False)
    nest: int
    inner: str

    def expression(self) -> str:
        """Writes the feature as text, for the manifest.

        Returns:
            The outer and inner primitives, value column and window.
        """
        return (
            f"{self.primitive}(per-row {self.inner}({self.value}) "
            f"in {self.caption(self.window)})"
        )

    def obstacle(
        self,
        primitives: Collection[str],  # noqa: ARG002 -- Feature.obstacle
        tables: Sequence[object | None],  # noqa: ARG002 -- Feature.obstacle
    ) -> str | None:
        """Why the relational engine cannot recompute the feature.

        Args:
            primitives: The primitives the engine computes.
            tables: The engine's declaration of each source.

        Returns:
            Always the reason: the engine has no depth-2 nest.
        """
        return "the engine has no depth-2 nest"

    def views(self, context: evaluation.Context) -> list[asof_view.View]:
        """Lists the views the feature reads.

        Args:
            context: The cases and routes the feature is evaluated over.

        Returns:
            The view of the mid table, then the view of the leaf table.
        """
        return [
            context.sources[self.source].view,
            context.nests[self.nest].leaf,
        ]

    def evaluate(self, context: evaluation.Context) -> pandas.Series:
        """Computes the feature for every target row through both views.

        Args:
            context: The cases and routes the feature is evaluated over.

        Returns:
            The feature values, one per target row in order.
        """
        rows = context.visible(self.source)
        route = context.nests[self.nest]
        pairs = evaluation.Primitive.within(rows, self.window).reset_index(
            drop=True
        )
        asked = pandas.DataFrame(
            {
                route.leaf.key: pairs[route.link].to_numpy(),
                asof_view.TARGET_COLUMN: numpy.arange(len(pairs)),
                asof_view.CUTOFF_COLUMN: pairs[
                    asof_view.CUTOFF_COLUMN
                ].to_numpy(),
            }
        )
        leaves = route.leaf.visible(asked)
        inner = evaluation.Primitive.named(self.inner).fold(
            leaves, self.value, self.window, len(pairs)
        )
        outer = pairs.assign(inner_value=inner.to_numpy())
        return evaluation.Primitive.named(self.primitive).fold(
            outer, "inner_value", None, context.count
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grammar:
    """The declared sources, routes and windows features are proposed from.

    Attributes:
        sources: Related tables as views; a `parent` source gives lookups,
            a `child` source gives windowed aggregates.
        nests: Depth-2 routes; each `mid` must be one of `sources`.
        windows: Windows in days; None means all visible rows.
    """

    sources: Sequence[Source]
    nests: Sequence[Nest] = ()
    windows: Sequence[float | None] = WINDOWS_DAYS

    def roll(
        self,
        index: int,
        table: str,
        numeric: Sequence[str],
        other: Sequence[str],
    ) -> list[Feature]:
        """Lists the windowed aggregates of a child source.

        Args:
            index: Position of the source.
            table: Name of the source's view.
            numeric: The numeric candidate columns.
            other: The other candidate columns.

        Returns:
            For each window, the value-free primitives, the numeric
            primitives of each numeric column and the distinct count of
            every column.
        """
        specs: list[Feature] = []
        for window in self.windows:
            label = Feature.caption(window)
            specs.extend(
                Feature(
                    name=f"{table}__{primitive}__{label}",
                    source=index,
                    primitive=primitive,
                    value=None,
                    window=window,
                )
                for primitive in evaluation.VALUE_FREE
            )
            specs.extend(
                Feature(
                    name=f"{table}__{primitive}__{column}__{label}",
                    source=index,
                    primitive=primitive,
                    value=column,
                    window=window,
                )
                for column in numeric
                for primitive in (*evaluation.NUMERIC_ONLY, evaluation.LAST)
            )
            specs.extend(
                Feature(
                    name=f"{table}__{evaluation.NUNIQUE}__{column}__{label}",
                    source=index,
                    primitive=evaluation.NUNIQUE,
                    value=column,
                    window=window,
                )
                for column in (*numeric, *other)
            )
        return specs

    def nest(self) -> list[Feature]:
        """Lists the depth-2 aggregates of the nests.

        Returns:
            For each nest and window, every outer primitive over every inner
            primitive of the leaf's numeric columns (of no column, for a
            count).
        """
        specs: list[Feature] = []
        for position, route in enumerate(self.nests):
            mid = next(k for k, s in enumerate(self.sources) if s is route.mid)
            numeric = Source(view=route.leaf, anchor=route.leaf.key).sift()[0]
            for window in self.windows:
                label = Feature.caption(window)
                for inner in NESTED_INNER:
                    for outer in NESTED_OUTER:
                        picks: list[str | None] = (
                            [None]
                            if inner == evaluation.COUNT
                            else list(numeric)
                        )
                        specs.extend(
                            Nested(
                                name=f"{route.mid.view.name}__{outer}__of__"
                                f"{route.leaf.name}__{inner}__"
                                f"{pick or '*'}__{label}",
                                source=mid,
                                primitive=outer,
                                value=pick,
                                window=window,
                                nest=position,
                                inner=inner,
                            )
                            for pick in picks
                        )
        return specs

    def propose(self) -> list[Feature]:
        """Lists every feature of the grammar for these sources.

        Returns:
            The feature specifications in a fixed order.
        """
        specs: list[Feature] = []
        for index, source in enumerate(self.sources):
            table = source.view.name
            numeric, other = source.sift()
            if source.role == PARENT:
                specs.extend(
                    Feature(
                        name=f"{table}__lookup__{column}",
                        kind=LOOKUP,
                        source=index,
                        primitive=evaluation.LAST,
                        value=column,
                        window=None,
                    )
                    for column in (*numeric, *other)
                )
                continue
            specs.extend(self.roll(index, table, numeric, other))
        specs.extend(self.nest())
        logger.info(
            "proposed %d features from %d sources and %d nests",
            len(specs),
            len(self.sources),
            len(self.nests),
        )
        return specs
