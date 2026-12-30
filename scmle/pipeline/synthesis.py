"""The ingest plan stage of a charter run.

A charter with an `ingest` block and a data spec that names `ingest_plan` read
their features from a database through the as-of views instead of from the
table alone. The stage runs before the data are split, so nothing it reads
depends on the confirmation set:

1. profile the tables, infer the grain and discover the links under the
   charter's budget (`Plan`); a unit verdict of `coarser` or `unknown`
   stops the run with the questions a person must settle;
2. read each table once through a consistent (snapshot-checked) read and wrap
   it in an `View` with its declared time rule;
3. synthesize the feature family for the run table's rows, at the cutoff
   `moment - lag`, capped at `B_feat`; the declared family size is fixed here;
4. compute every kept feature again with the relational engine
   (`scmle.data.relational.engine`) from the same extracts: a feature that
   differs beyond `AGREEMENT` stops the run, and the summary's `engine`
   entry names each feature the engine has no primitive or rule for
   (`std`, `nunique`, `time_since_last`, depth-2 nests, a `non_versioned`
   view with an event time);
5. return the feature columns, the manifest and the provenance table, which
   the caller joins to the table and hands to the admissibility stage.

The plan file (JSON) names the table store and the views; the charter fixes
the budget, windows, lag and tolerances, so they are hashed and signed:

    {"database": "warehouse.sqlite",     # or "store": {"kind", "path"}
     "key": "customer_id", "moment": "moment",       # columns of the run table
     "tables": ["customers", "orders"],
     "unit": "customer", "target_table": "customers",
     "declared": [{"child": ..., "child_columns": [...], "parent": ...,
                   "parent_columns": [...]}],
     "views": [{"name": "orders", "table": "orders", "order_by": "order_id",
                "key": "customer_id", "target_key": "customer_id",
                "role": "child", "event_time": "created", "permissive": false,
                "cardinality": "one_to_many",
                "rule": {"mode": "transaction", "known_column": "recorded",
                         "delta_rec_days": 0.0,
                         "attestation": {"attestor": ..., ...}}}],
     "nests": [{"mid": 0, "table": "events", "order_by": "order_id, created",
                "key": "order_id", "mid_id": "order_id", ...same view keys}]}

The tables live in a SQLite database (`database`, or a `store` of kind
`sqlite`), a Parquet folder (`parquet`) or a CSV set (`csv`); see
`scmle.data.relational.stores`. A folder is mirrored once into a SQLite file
in a scratch directory for the run, its row counts checked, and every read,
profile and source query below runs on that mirror; the source queries of a
`reconcile` block then check the extract against the mirror, not the files.
A view may declare its `cardinality`: `one_to_many` is the `child` role,
`many_to_one` the `parent` role, and a `many_to_one` table whose rows repeat
a (key, event time, recorded time) value stops the run before anything is
synthesized (`scmle.data.relational.schema`).

Entity resolution of the run table itself is `grouping.Grouping`. With a
`reconcile` block the extracted views are
compared with the totals it declares and with the source database itself,
which is queried for the row count, the declared column sums and the key
checksum of each declared view (`declared.Frames.survey`, built on
`reconcile.Report.crosscheck`), before anything is synthesized; a mismatch
stops the run and names each quantity (`declared.Report.require`).
"""

import dataclasses
import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Any
from typing import Self

import pandas

from scmle.assurance.admissibility import provenance
from scmle.assurance.charter import ingest
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest import budget
from scmle.assurance.ingest import declared
from scmle.assurance.ingest import joins
from scmle.assurance.ingest import profile
import scmle.assurance.ingest.plan
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
from scmle.assurance.ingest.synthesize import selection
from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers import connectors
from scmle.data.relational import engine
from scmle.data.relational import schema
from scmle.data.relational import stores

logger = logging.getLogger(__name__)

MANIFEST = "feature_manifest.json"
PROVENANCE = "ingest_field_provenance.json"
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ORDER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(, ?[A-Za-z_][A-Za-z0-9_]*)*$")
BATCH_ROWS = 1000
# The view role each declared cardinality stands for.
ROLES = {schema.MANY: grammar.CHILD, schema.ONE: grammar.PARENT}
# The engine primitive that computes each synthesizer primitive; `std`,
# `nunique` and `time_since_last` have none. A lookup is `last` over every
# visible row, which is the synthesizer's definition of it.
PRIMITIVES = {
    evaluation.COUNT: engine.COUNT,
    evaluation.SUM: engine.SUM,
    evaluation.MEAN: engine.MEAN,
    evaluation.MIN: engine.MIN,
    evaluation.MAX: engine.MAX,
    evaluation.LAST: engine.LAST,
    evaluation.SLOPE: engine.TREND,
}
# Largest relative (and absolute) difference allowed between a synthesized
# feature and the engine's. Both sum the same float64 values in different
# orders, which agree to about n * 2.2e-16 relative for n rows per target
# (1e-12 at a million rows); a slope divides two such sums, which at most
# squares the condition of its time spread. 1e-8 keeps four orders of
# headroom above that, and is the reference tolerance (`reference_rel_tol`)
# the C3 evidence holds statistics to.
AGREEMENT = 1e-8


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Output:
    """What the stage produced.

    Attributes:
        features: One column per kept feature, indexed like the run table.
        declared: The declared family size (kept features).
        records: Field provenance of the kept features, for the
            admissibility tests.
        documents: File name to JSON-ready content (the ingest plan's own
            files are written by `Plan`).
        summary: The ingest plan's summary (whether the budget cut the run
            short, source queries, unit verdict, accepted links, open
            questions) plus `declared_family_size` and the number of
            `proposed` features, for the run event.
    """

    features: pandas.DataFrame
    declared: int
    records: tuple[provenance.Pedigree, ...]
    documents: dict[str, dict[str, Any]]
    summary: dict[str, Any]

    @classmethod
    def deliver(
        cls, found: Any, table: Any, report: records.Layout | None, summary: Any
    ) -> Self:
        """Packs the synthesized features with the documents describing them.

        Args:
            found: The synthesis result.
            table: Its field provenance.
            report: The reconciliation report, or None.
            summary: The ingest plan's summary.

        Returns:
            The ingest output.
        """
        documents = {
            MANIFEST: found.encode(),
            PROVENANCE: table.encode(),
        }
        if report is not None:
            documents[declared.FILE] = report
        return cls(
            features=found.frame,
            declared=found.family,
            records=table.fields,
            documents=documents,
            summary={
                **summary,
                "declared_family_size": found.family,
                "proposed": len(found.manifest),
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Entry:
    """One view or nest entry of an ingest plan.

    Attributes:
        record: The entry: its table, `order_by` clause, key, time rule,
            event time column, name, role or cardinality and whether it is
            permissive.
    """

    record: records.Layout

    def name(self) -> str:
        """The view's name: its `name`, else its table.

        Returns:
            The name.
        """
        return str(self.record.get("name", self.record["table"]))

    def role(self) -> str:
        """The view role the entry states or its cardinality implies.

        Returns:
            `child` or `parent`; `child` when the entry states neither.

        Raises:
            ConfigError: If the cardinality is unknown or contradicts the
                role.
        """
        record = self.record
        cardinality = record.get("cardinality")
        if cardinality is None:
            return str(record.get("role", grammar.CHILD))
        if cardinality not in ROLES:
            logger.debug("an ingest plan cardinality is unknown")
            raise errors.ConfigError(
                f"ingest plan cardinality {cardinality!r} is not one of "
                f"{sorted(ROLES)}"
            )
        if record.get("role", ROLES[cardinality]) != ROLES[cardinality]:
            raise errors.ConfigError(
                f"ingest plan view {record.get('name', record['table'])!r} is "
                f"{cardinality} but has role {record['role']!r}"
            )
        return ROLES[cardinality]

    def table(self) -> str:
        """The entry's table, a bare SQL identifier.

        Returns:
            The table name unchanged.

        Raises:
            ConfigError: If the table is not a string matching the
                identifier pattern.
        """
        value = self.record["table"]
        if not isinstance(value, str) or not IDENTIFIER.match(value):
            logger.debug("an ingest plan table is not a name")
            raise errors.ConfigError(
                f"ingest plan table {value!r} is not a name"
            )
        return value

    def rule(self, spec: ingest.Ingestion) -> asof_view.Timing:
        """The time rule the entry declares.

        The entry's `rule` holds its mode, optional known-time column,
        optional recording delay and optional attestation.

        Args:
            spec: The charter's ingest settings, whose recording delay
                applies when the rule gives none.

        Returns:
            The time rule, with no delay for a non-versioned view.
        """
        stated = self.record["rule"]
        note = stated.get("attestation")
        delay = stated.get("delta_rec_days", spec.reconciliation)
        return asof_view.Timing.build(
            mode=stated["mode"],
            recorded=stated.get("known_column"),
            delay=None
            if stated["mode"] == asof_view.NON_VERSIONED
            else float(delay),
            attestation=None
            if note is None
            else provenance.Attestation.decode(note),
        )

    def hold(self, extract: pandas.DataFrame) -> None:
        """Holds the extract to the cardinality the entry declares.

        Args:
            extract: The table extracted for the entry.

        Raises:
            ConfigError: If the entry's cardinality is malformed.
            SchemaError: If a declared column is absent, or a `many_to_one`
                table repeats a (key, event time, recorded time) value.
        """
        record = self.record
        if "cardinality" not in record:
            return
        self.role()
        name = self.name()
        rule = record.get("rule", {})
        timed = rule.get("mode") != asof_view.NON_VERSIONED
        layout = schema.Schema(
            tables=(
                schema.Table(
                    name=name,
                    event=record.get("event_time") if timed else None,
                    known=rule.get("known_column") if timed else None,
                ),
            ),
            links=(
                schema.Link.declare(
                    table=name,
                    key=record["key"],
                    target=str(record.get("target_key", record["key"])),
                    cardinality=str(record["cardinality"]),
                ),
            ),
        )
        layout.check({name: extract})

    def read(self, factory: Any) -> pandas.DataFrame:
        """The entry's table, read once with a snapshot check.

        A read that sees the table change on every attempt fails with the
        snapshot check's own `TornError`.

        Args:
            factory: Opens a database connection.

        Returns:
            The table's rows as read in one consistent snapshot.

        Raises:
            ConfigError: If the table name is not an identifier or `order_by`
                is not a valid ordering.
        """
        table = self.table()
        order = str(self.record["order_by"])
        if not ORDER.match(order):
            raise errors.ConfigError(
                f"ingest plan order_by {order!r} is invalid"
            )
        query = f"SELECT * FROM {table} ORDER BY {order}"  # noqa: S608 -- identifier and ORDER-matched clause only # nosec B608
        connector = connectors.Database("sqlite://ingest", query, factory)
        return profile.Reading.untorn(connector, BATCH_ROWS).frame

    def load(
        self,
        factory: Any,
        spec: ingest.Ingestion,
        frame: pandas.DataFrame | None = None,
    ) -> asof_view.View:
        """The entry's table as an as-of view.

        Args:
            factory: Opens a database connection.
            spec: The charter's ingest settings.
            frame: The table already extracted, or None to read it.

        Returns:
            The as-of view over the table.
        """
        record = self.record
        table = self.table()
        if frame is None:
            frame = self.read(factory)
        return asof_view.View(
            frame,
            record["key"],
            self.rule(spec),
            record.get("event_time"),
            record.get("name", table),
            bool(record.get("permissive", False)),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Agreement:
    """The relational engine's recomputation of the synthesized features.

    Attributes:
        spec: The charter's ingest settings (windows and lag).
        moment: The target rows' moment column.
    """

    spec: ingest.Ingestion
    moment: str

    @staticmethod
    def timing(view: asof_view.View) -> schema.Table | None:
        """The engine's declaration of a view's table and time rule.

        Args:
            view: The as-of view.

        Returns:
            The table, or None when the engine has no rule like the view's:
            a `non_versioned` view with an event time (the synthesizer
            windows and orders its rows by that time but shows them at every
            cutoff, while the engine's static table has no times) or a
            versioned view without a recording delay.
        """
        rule = view.rule
        if rule.mode == asof_view.NON_VERSIONED:
            return None if view.time else schema.Table(name=view.name)
        if rule.delay is None:
            return None
        known = rule.recorded if rule.mode == asof_view.TRANSACTION else None
        return schema.Table(
            name=view.name, event=view.time, known=known, delay=rule.delay
        )

    @staticmethod
    def reason(
        feature: grammar.Feature, tables: list[schema.Table | None]
    ) -> str | None:
        """Why the engine cannot recompute a synthesized feature.

        Args:
            feature: The synthesized feature.
            tables: The engine's declaration of each source, from `timing`.

        Returns:
            The reason, or None when the engine computes the same feature.
        """
        if feature.kind == "nested":
            return "the engine has no depth-2 nest"
        if feature.primitive not in PRIMITIVES:
            return f"the engine has no {feature.primitive}"
        if tables[feature.source] is None:
            return "the engine has no time rule like its view's"
        return None

    def confirm(
        self,
        found: selection.Selection,
        targets: pandas.DataFrame,
        sources: list[grammar.Source],
        nests: list[grammar.Nest],
        extracts: list[pandas.DataFrame],
    ) -> dict[str, Any]:
        """Recomputes the kept features with the relational engine.

        Every kept feature the engine can compute (`reason`) is computed
        again by `engine.Engine.features` from the same extracts, at the same
        cutoffs, and must equal the synthesizer's within `AGREEMENT`.

        Args:
            found: The synthesis result.
            targets: The target rows the features are for, with the
                `moment` column.
            sources: The synthesis sources, one per plan view.
            nests: The depth-2 routes.
            extracts: The table extracted for each source.

        Returns:
            The number of features checked, each one not checked with the
            reason, and the tolerance.

        Raises:
            DataError: If a feature differs from the engine's.
            InputError: If a target row has no moment.
        """
        spec = self.spec
        tables = [self.timing(s.view) for s in sources]
        kept = grammar.Grammar(
            sources=sources, nests=nests, windows=spec.windows
        ).propose()
        kept = [f for f in kept if f.name in found.frame.columns]
        unchecked = {f.name: r for f in kept if (r := self.reason(f, tables))}
        checked = [f for f in kept if f.name not in unchecked]
        aggregates = [
            engine.Aggregate(
                link=sources[f.source].view.name,
                primitive=PRIMITIVES[f.primitive],
                value=f.value,
                window=f.window,
            )
            for f in checked
        ]
        named = zip(tables, sources, extracts, strict=True)
        known = [(t, s, x) for t, s, x in named if t is not None]
        layout = schema.Schema(
            tables=tuple(t for t, s, x in known),
            links=tuple(
                schema.Link.declare(
                    table=t.name, key=s.view.key, target=s.anchor
                )
                for t, s, x in known
            ),
        )
        built = engine.Engine(layout, {t.name: x for t, s, x in known})
        computed = built.features(targets, self.moment, aggregates, spec.lag)
        differ = [
            f.name
            for f, a in zip(checked, aggregates, strict=True)
            if not engine.Engine.agree(
                found.frame[f.name], computed[a.name], AGREEMENT
            )
        ]
        if differ:
            logger.error("%d synthesized features disagree", len(differ))
            raise errors.DataError(
                f"{len(differ)} synthesized features differ from the "
                f"relational engine's beyond {AGREEMENT:g}: {differ}"
            )
        return {
            "checked": len(checked),
            "unchecked": unchecked,
            "tolerance": AGREEMENT,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """An ingest plan document under the charter's ingest settings.

    Attributes:
        document: The loaded ingest plan, which holds at least the `key`,
            `moment`, `tables` and `views` entries and a `database` or a
            `store` (a `path` and an optional `kind`, one of
            `stores.Store.kinds`, recognised from the path when absent).
        spec: The charter's ingest settings.
    """

    document: records.Layout
    spec: ingest.Ingestion

    @classmethod
    def read(cls, path: str, spec: ingest.Ingestion) -> Self:
        """Reads the ingest plan file.

        Args:
            path: Path of the JSON ingest plan.
            spec: The charter's ingest settings.

        Returns:
            The recipe of the plan document.

        Raises:
            ConfigError: If the file cannot be read or parsed, is not a JSON
                object, or lacks a required key.
        """
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.debug("the ingest plan file cannot be read")
            raise errors.ConfigError(
                f"cannot read ingest plan {path}: {error}"
            ) from error
        needed = ("key", "moment", "tables", "views")
        if not isinstance(document, dict) or any(
            k not in document for k in needed
        ):
            raise errors.ConfigError(f"ingest plan {path} needs keys {needed}")
        if ("database" in document) == ("store" in document):
            raise errors.ConfigError(
                f"ingest plan {path} needs one of `database` and `store`"
            )
        return cls(document=document, spec=spec)

    def entries(self) -> list[Entry]:
        """The plan's view entries, then its nest entries.

        Returns:
            One entry per view and nest.
        """
        listed = [*self.document["views"], *self.document.get("nests", [])]
        return [Entry(record=record) for record in listed]

    def locate(self) -> stores.Store:
        """The table store the plan names.

        Returns:
            The store.

        Raises:
            ConfigError: If the plan names no store, or a malformed or absent
                one.
        """
        if "database" in self.document:
            return stores.Database(self.document["database"])
        entry = self.document.get("store")
        if not isinstance(entry, dict) or not isinstance(
            entry.get("path"), str
        ):
            raise errors.ConfigError("ingest plan store needs a `path`")
        return stores.Store.locate(entry["path"], entry.get("kind"))

    def hold(self, extracts: list[pandas.DataFrame]) -> None:
        """Holds each extract to the cardinality its entry declares.

        Args:
            extracts: The table extracted for each entry.

        Raises:
            ConfigError: If an entry's cardinality is malformed.
            SchemaError: If a declared column is absent, or a `many_to_one`
                table repeats a (key, event time, recorded time) value.
        """
        for entry, extract in zip(self.entries(), extracts, strict=True):
            entry.hold(extract)

    def configure(
        self,
    ) -> tuple[scmle.assurance.ingest.plan.Config, budget.Budget]:
        """The ingest plan's settings and query budget.

        Returns:
            The plan settings and the query, scan, time and feature budget.
        """
        document, spec = self.document, self.spec
        settings = scmle.assurance.ingest.plan.Config(
            tables=tuple(document["tables"]),
            unit=document.get("unit"),
            target=document.get("target_table"),
            violation=spec.tolerances.key,
            null=spec.tolerances.null,
            orphans=spec.tolerances.link,
            declared=joins.Reference.decode(document.get("declared", [])),
        )
        limits = budget.Budget(
            queries=spec.queries,
            scanned=spec.scanned,
            seconds=spec.seconds,
            features=spec.features,
        )
        return settings, limits

    def reconcile(
        self,
        expectation: ingest.Expectation,
        extracts: list[pandas.DataFrame],
        factory: Any,
    ) -> records.Layout:
        """Checks the extracts against the declared and source totals.

        Args:
            expectation: The charter's `reconcile` block.
            extracts: The table extracted for each entry.
            factory: Opens a database connection.

        Returns:
            The reconciliation report, with the source-queried checks.
        """
        entries = self.entries()
        frames = {
            entry.name(): extract
            for entry, extract in zip(entries, extracts, strict=True)
        }
        tables = {entry.name(): entry.table() for entry in entries}
        extracted = declared.Frames(
            frames=frames, tolerance=self.spec.reconciliation
        )
        report = extracted.reconcile(expectation)
        report["source_checks"] = extracted.survey(tables, expectation, factory)
        report["source_passed"] = all(
            c["passed"] for c in report["source_checks"]
        )
        return report

    def assemble(
        self, factory: Any, extracts: list[pandas.DataFrame]
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        """Builds the as-of views, sources, leaves and nests of the plan.

        Args:
            factory: Opens a database connection.
            extracts: The table extracted for each view, then each nest.

        Returns:
            The views, their synthesis sources, the nest leaves and the
            nests.
        """
        spec = self.spec
        listed = [Entry(record=v) for v in self.document["views"]]
        nested = self.document.get("nests", [])
        count = len(listed)
        views = [
            entry.load(factory, spec, extract)
            for entry, extract in zip(listed, extracts[:count], strict=True)
        ]
        sources = [
            grammar.Source(
                view=view,
                anchor=entry.record.get("target_key", entry.record["key"]),
                role=entry.role(),
            )
            for view, entry in zip(views, listed, strict=True)
        ]
        leaves = [
            Entry(record=n).load(factory, spec, extract)
            for n, extract in zip(nested, extracts[count:], strict=True)
        ]
        nests = [
            grammar.Nest(mid=sources[n["mid"]], leaf=leaf, link=n["mid_id"])
            for leaf, n in zip(leaves, nested, strict=True)
        ]
        return views, sources, leaves, nests

    def run(self, frame: pandas.DataFrame, directory: Path | None) -> Output:
        """Runs the ingest plan, then synthesizes features for `frame`.

        Args:
            frame: The target rows; it must hold the ingest plan's key and
                moment columns.
            directory: Directory the ingest plan writes its records into, or
                None to use a temporary one that is discarded.

        Returns:
            The synthesized feature frame with its declared family size,
            provenance fields, documents to write and a summary.

        Raises:
            BlockedError: If the unit verdict is `coarser` or `unknown`, or
                the extracted views do not reproduce the declared or
                source-queried totals of the charter's `reconcile` block.
            ConfigError: If `frame` lacks the key or moment column the ingest
                plan names, the store it names is absent or malformed, or a
                table, ordering or cardinality it names is not valid.
            SchemaError: If a view declared `many_to_one` repeats a version.
            DataError: If a synthesized feature differs from the relational
                engine's.
            InputError: If a row of `frame` has no moment.
        """
        key, moment = self.document["key"], self.document["moment"]
        missing = [c for c in (key, moment) if c not in frame.columns]
        if missing:
            raise errors.ConfigError(
                f"ingest plan names columns {missing} absent"
            )
        store = self.locate()
        with tempfile.TemporaryDirectory() as mirror:
            return self.synthesis(frame, store.factory(mirror), directory)

    def synthesis(
        self, frame: pandas.DataFrame, factory: Any, directory: Path | None
    ) -> Output:
        """Plans, extracts, checks and synthesizes over one table store.

        Args:
            frame: The target rows, holding the plan's key and moment
                columns.
            factory: Opens a read-only connection to the store (or its
                mirror).
            directory: Directory the ingest plan writes its records into, or
                None.

        Returns:
            The stage output, as `run` describes it.

        Raises:
            BlockedError: If the unit verdict is `coarser` or `unknown`, or a
                reconciliation check fails.
        """
        spec = self.spec
        key, moment = self.document["key"], self.document["moment"]
        settings, limits = self.configure()
        with tempfile.TemporaryDirectory() as scratch:
            folder = directory if directory is not None else Path(scratch)
            plan = scmle.assurance.ingest.plan.Plan(
                folder, factory, settings, limits
            )
            summary = plan.execute()
        verdict = plan.verdict
        if verdict is not None and verdict.blocks:
            logger.info("the charter unit does not match the target grain")
            raise errors.BlockedError(
                f"the charter unit {verdict.unit!r} does not match the grain "
                f"of the target table ({verdict.verdict}): {verdict.reason}",
                {"questions": list(verdict.questions)},
            )
        extracts = [entry.read(factory) for entry in self.entries()]
        self.hold(extracts)
        report = None
        if spec.reconcile is not None:
            report = self.reconcile(spec.reconcile, extracts, factory)
            declared.Report(document=report).require()
        views, sources, leaves, nests = self.assemble(factory, extracts)
        targets = frame[[key, moment]].reset_index(drop=True)
        found = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment=moment,
                sources=sources,
                nests=nests,
                lag=spec.lag,
            ),
            windows=spec.windows,
            cap=spec.features,
            strict=spec.strict,
        )
        count = len(self.document["views"])
        checks = Agreement(spec=spec, moment=moment).confirm(
            found, targets, sources, nests, extracts[:count]
        )
        table = found.lineage(spec.lag, [*views, *leaves])
        logger.info("%d features synthesized", found.family)
        return Output.deliver(
            found, table, report, {**summary, "engine": checks}
        )
