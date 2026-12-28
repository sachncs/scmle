"""Point-in-time checks for ingestion: differential, metamorphic, late arrival.

* Differential: the vectorised synthesis equals `ingest_naive`, a row-by-row
  reference written separately from the code under test, on random schemas.
  Floating sums are compared to a relative 1e-9 (the two add in different
  orders); counts and distinct counts are compared exactly by the same test
  because they are integers in a float.
* Metamorphic: rewriting every child row that is not yet known at a target's
  cutoff (its values, its event time, even its key) leaves that target's
  feature unchanged.
* Late arrival: on worlds with late arrivals and backfills, an event-time-only
  filter leaks rows recorded after the cutoff, and the view does not.

All three draw only from `randomness.Stream.spawn`.
"""

import dataclasses

import numpy
import pandas

from benchmarks.qualification import ingest_naive
from benchmarks.qualification import ingest_worlds
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
from scmle.runtime import randomness

RTOL = 1e-9
# share of feature values left missing
MISSING_VALUE_SHARE = 0.15
# share of recording times left missing
MISSING_RECORDED_SHARE = 0.1
# chance that a view declares its recording time known
KNOWN_SHARE = 0.5
# chance that a random schema is nested
NESTED_SHARE = 0.3


@dataclasses.dataclass
class Schema:
    """A random parent/child/leaf schema and the feature to compare.

    Attributes:
        targets: Parent rows with a key `cid` and a cutoff time `moment`.
        orders: Child rows with key `cid`, id `oid`, event time `ev`,
            recorded time `rec` and value `val`.
        items: Leaf rows with key `oid`, `ev`, `rec` and `val`.
        known: Whether the orders carry a recorded time (transaction time)
            rather than an event time plus delay.
        leaf_known: The same for the items.
        delta: Delay added to the event time when no recorded time is known.
        lag: Gap kept between a target's cutoff and the data it may read.
        window: Look-back window of the feature, or None for unbounded.
        primitive: Aggregate of the plain feature.
        inner: Inner aggregate of the nested feature.
        outer: Outer aggregate of the nested feature.
        nested: Whether the feature is nested through the items.
    """

    targets: pandas.DataFrame
    orders: pandas.DataFrame
    items: pandas.DataFrame
    known: bool
    leaf_known: bool
    delta: float
    lag: float
    window: float | None
    primitive: str
    inner: str
    outer: str
    nested: bool


def random_schema(seed: int, name: str = "ingest.check.schema") -> Schema:
    """One random schema, with ties, gaps, late rows and shared keys.

    Args:
        seed: Run seed.
        name: Component name the random stream is derived from.

    Returns:
        The schema, drawn only from `randomness.component_rng(seed, name, 0)`.
    """
    rng = randomness.Stream(seed=seed, component=name, index=0).spawn()
    n_targets = int(rng.integers(3, 12))
    keys = int(rng.integers(2, 6))
    targets = pandas.DataFrame(
        {
            "cid": rng.integers(0, keys, n_targets),
            "moment": rng.choice(
                [rng.uniform(20, 100), float(rng.integers(20, 100))], n_targets
            ),
        }
    )
    rows = int(rng.integers(0, 40))
    event = numpy.round(rng.uniform(0, 100, rows), int(rng.integers(0, 2)))
    value = rng.normal(size=rows).round(int(rng.integers(0, 3)))
    value[rng.random(rows) < MISSING_VALUE_SHARE] = numpy.nan
    recorded = event + rng.exponential(2.0, rows).round(1)
    recorded[rng.random(rows) < MISSING_RECORDED_SHARE] = numpy.nan
    orders = pandas.DataFrame(
        {
            "cid": rng.integers(0, keys, rows),
            "oid": numpy.arange(rows),
            "ev": event,
            "rec": recorded,
            "val": value,
        }
    )
    leaf_rows = int(rng.integers(0, 60))
    leaf_event = numpy.round(
        rng.uniform(0, 100, leaf_rows), int(rng.integers(0, 2))
    )
    leaf_value = rng.normal(size=leaf_rows).round(2)
    leaf_value[rng.random(leaf_rows) < MISSING_VALUE_SHARE] = numpy.nan
    leaf_recorded = leaf_event + rng.exponential(3.0, leaf_rows).round(1)
    leaf_recorded[rng.random(leaf_rows) < MISSING_RECORDED_SHARE] = numpy.nan
    items = pandas.DataFrame(
        {
            "oid": rng.integers(0, max(rows, 1), leaf_rows),
            "ev": leaf_event,
            "rec": leaf_recorded,
            "val": leaf_value,
        }
    )
    return Schema(
        targets,
        orders,
        items,
        known=bool(rng.random() < KNOWN_SHARE),
        leaf_known=bool(rng.random() < KNOWN_SHARE),
        delta=float(rng.choice([0.0, 1.0, 2.5])),
        lag=float(rng.choice([0.0, 1.5, 3.0])),
        window=(None, 7.0, 30.0)[int(rng.integers(0, 3))],
        primitive=str(rng.choice(evaluation.PRIMITIVES)),
        inner=str(rng.choice(grammar.NESTED_INNER)),
        outer=str(rng.choice(["mean", "max", "sum", "count", "last", "std"])),
        nested=bool(rng.random() < NESTED_SHARE),
    )


def views(schema: Schema) -> tuple[grammar.Source, asof_view.View]:
    """The order source and the item view of a schema.

    Args:
        schema: The schema.

    Returns:
        The synthesis source over the orders and the as-of view over the
        items.
    """

    def rule(known: bool) -> asof_view.Timing:
        """The time rule of a table.

        Args:
            known: Whether the table has a recorded time.

        Returns:
            A transaction-time rule on `rec` when known, otherwise an
            event-delay rule; both with the schema's delta.
        """
        if known:
            return asof_view.Transaction(recorded="rec", delay=schema.delta)
        return asof_view.Delay(delay=schema.delta)

    orders = asof_view.View(
        schema.orders, "cid", rule(schema.known), "ev", "orders"
    )
    items = asof_view.View(
        schema.items, "oid", rule(schema.leaf_known), "ev", "items"
    )
    return grammar.Source(view=orders, anchor="cid"), items


def fast_feature(schema: Schema) -> pandas.Series:
    """The feature computed by the code under test.

    Args:
        schema: The schema.

    Returns:
        The vectorised feature, one value per target.
    """
    source, items = views(schema)
    if schema.nested:
        spec = grammar.Nested(
            name="f",
            source=0,
            primitive=schema.outer,
            value=None if schema.inner == evaluation.COUNT else "val",
            window=schema.window,
            nest=0,
            inner=schema.inner,
        )
        nest = grammar.Nest(mid=source, leaf=items, link="oid")
        return spec.evaluate(
            evaluation.Context(
                targets=schema.targets,
                moment="moment",
                sources=[source],
                nests=[nest],
                lag=schema.lag,
            )
        )
    value = None if schema.primitive in evaluation.VALUE_FREE else "val"
    spec = grammar.Feature(
        name="f",
        source=0,
        primitive=schema.primitive,
        value=value,
        window=schema.window,
    )
    return spec.evaluate(
        evaluation.Context(
            targets=schema.targets,
            moment="moment",
            sources=[source],
            lag=schema.lag,
        )
    )


def naive_feature(schema: Schema) -> list[float]:
    """The same feature by the reference implementation.

    Args:
        schema: The schema.

    Returns:
        The row-by-row feature, one value per target.
    """
    known = "rec" if schema.known else None
    leaf_known = "rec" if schema.leaf_known else None
    if schema.nested:
        return ingest_naive.nested_feature(
            schema.targets,
            "cid",
            "moment",
            schema.orders,
            "cid",
            "oid",
            "ev",
            known,
            schema.items,
            "oid",
            "ev",
            leaf_known,
            None if schema.inner == evaluation.COUNT else "val",
            schema.inner,
            schema.outer,
            schema.window,
            schema.window,
            schema.lag,
            schema.delta,
        )
    value = None if schema.primitive in evaluation.VALUE_FREE else "val"
    return ingest_naive.aggregate_feature(
        schema.targets,
        "cid",
        "moment",
        schema.orders,
        "cid",
        "ev",
        known,
        value,
        schema.primitive,
        schema.window,
        schema.lag,
        schema.delta,
    )


def same(left: numpy.ndarray, right: numpy.ndarray) -> bool:
    """Equal within the floating tolerance, NaN equal to NaN.

    Args:
        left: First array.
        right: Second array.

    Returns:
        True if every pair is within a relative and absolute `RTOL`.
    """
    return bool(
        numpy.allclose(
            left.astype(float),
            right.astype(float),
            rtol=RTOL,
            atol=RTOL,
            equal_nan=True,
        )
    )


def differential_equal(seed: int) -> bool:
    """Whether fast and naive agree on the schema of this seed.

    Args:
        seed: Run seed.

    Returns:
        True if the vectorised and the reference features agree.
    """
    schema = random_schema(seed)
    fast = fast_feature(schema).to_numpy()
    return same(fast, numpy.array(naive_feature(schema)))


def metamorphic_unchanged(seed: int) -> bool:
    """Whether rewriting not-yet-known rows leaves target 0 unchanged.

    The rows rewritten are those whose known time exceeds target 0's cutoff.
    Their value and key are replaced at random, and their event time too when
    they have a recorded time; the recorded time column is untouched, because
    the rule reads it.

    Args:
        seed: Run seed.

    Returns:
        True if the feature of target 0 is the same before and after.
    """
    schema = random_schema(seed, "ingest.check.meta")
    rng = randomness.Stream(
        seed=seed, component="ingest.check.meta.noise", index=0
    ).spawn()
    schema.targets = schema.targets.iloc[:1].reset_index(drop=True)
    schema.known = True
    schema.leaf_known = True
    cutoff = float(schema.targets["moment"].iloc[0]) - schema.lag
    before = fast_feature(schema).to_numpy()
    for frame in (schema.orders, schema.items):
        recorded = frame["rec"].to_numpy()
        fallback = frame["ev"].to_numpy() + schema.delta
        known = numpy.where(numpy.isnan(recorded), fallback, recorded)
        later = known > cutoff
        count = int(later.sum())
        frame.loc[later, "val"] = rng.normal(size=count) * 1000.0
        # With no recorded time the rule reads the event time, so that one
        # stays; every other field of an unknown row is free to change.
        free = later & ~numpy.isnan(recorded)
        frame.loc[free, "ev"] = rng.uniform(-50, 200, int(free.sum()))
        if "cid" in frame.columns:
            frame.loc[later, "cid"] = rng.integers(0, 6, count)
    after = fast_feature(schema).to_numpy()
    return same(before, after)


@dataclasses.dataclass(frozen=True)
class Leaks:
    """Rows read that were recorded after their cutoff, in one world.

    Attributes:
        baseline: Leaked rows of an event-time-only filter.
        view: Leaked rows of the as-of view.
    """

    baseline: int
    view: int


def late_leaks(seed: int) -> Leaks:
    """Leaked rows of an event-time-only filter and of the view.

    Args:
        seed: Run seed of the late-arrival world.

    Returns:
        The counts of rows recorded after the cutoff that each method read.
    """
    world = ingest_worlds.late_world(seed)
    cutoff = world.targets["moment"].to_numpy() - world.lag_days
    asked = pandas.DataFrame(
        {
            "cid": world.targets["cid"].to_numpy(),
            asof_view.TARGET_COLUMN: numpy.arange(len(world.targets)),
            asof_view.CUTOFF_COLUMN: cutoff,
        }
    )
    view = asof_view.View(
        world.child,
        "cid",
        asof_view.Transaction(recorded="recorded", delay=0.0),
        "event_time",
        "events",
    )
    seen = view.visible(asked)
    view_leaks = int((seen["recorded"] > seen[asof_view.CUTOFF_COLUMN]).sum())
    joined = asked.merge(world.child, on="cid")
    by_event = joined.loc[
        joined["event_time"] <= joined[asof_view.CUTOFF_COLUMN]
    ]
    baseline = int(
        (by_event["recorded"] > by_event[asof_view.CUTOFF_COLUMN]).sum()
    )
    return Leaks(baseline, view_leaks)
