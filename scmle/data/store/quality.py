"""Quality gates before training and before inference, with a declared policy.

A `Gate` holds rules. Each rule has a `policy` that says, in advance,
what a violation means:

``fail``
    The run stops: `GateError`, carrying the report.
``quarantine``
    The offending rows are removed from the data that continues, and written
    with the report under ``quarantine/<snapshot id>/`` in the store. A rule
    that is about the whole dataset (schema, freshness, row count, null
    fraction) has no rows to remove, so its quarantine holds the whole snapshot:
    a marker is written, the run stops with `GateError(quarantined=True)` and a
    later run of the same snapshot is refused without evaluation until the
    marker is removed.
``warn``
    The finding is recorded in the report and the data continues unchanged.

Every rule is evaluated before anything acts, so a report is complete. The
report is written to ``quality/`` in the store whatever the outcome. Rules
apply to the stages they name (`train`, `inference`).
"""

import abc
from collections.abc import Collection
from collections.abc import Sequence
import dataclasses
import enum
import json
import logging
from typing import Any

import pandas

from scmle.contracts import errors
from scmle.data.store import snapshot
from scmle.storage import objectstore

logger = logging.getLogger(__name__)

QUARANTINE = "quarantine"
QUALITY = "quality"
MARKER = "DATASET.json"


class Severity(enum.StrEnum):
    """What a violation of a rule means."""

    FAIL = "fail"
    QUARANTINE = "quarantine"
    WARN = "warn"


class Stage(enum.StrEnum):
    """When a gate runs."""

    TRAIN = "train"
    INFERENCE = "inference"


BOTH = frozenset(Stage)


class GateError(errors.DataError):
    """The data failed a rule whose policy stops the run.

    Attributes:
        report: The complete gate report.
        quarantined: Whether the snapshot was held back (not just failed).
    """

    category = "quality"

    def __init__(
        self, message: str, report: "Assessment", *, quarantined: bool = False
    ) -> None:
        """Initializes the error.

        Args:
            message: What failed.
            report: The gate report.
            quarantined: Whether the snapshot is quarantined.
        """
        super().__init__(message, {"decision": report.decision})
        self.report = report
        self.quarantined = quarantined


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """What one rule found.

    Attributes:
        rule: Rule name.
        policy: The rule's declared policy.
        passed: Whether the data satisfied it.
        violations: Violating rows, or 1 for a dataset-level violation.
        granular: Whether `rows` identify the violations.
        rows: Positions of violating rows (empty for dataset-level rules).
        detail: Human-readable explanation.
    """

    rule: str
    policy: Severity
    passed: bool
    violations: int
    granular: bool
    rows: tuple[int, ...]
    detail: str

    def encode(self) -> dict[str, Any]:
        """Converts the finding to plain data.

        Returns:
            A dict of the fields, with the policy as its string value, at
            most 20 row positions as a list.
        """
        record = dataclasses.asdict(self)
        record["policy"] = self.policy.value
        record["rows"] = list(self.rows[:20])
        return record


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """The outcome of one gate run.

    Attributes:
        stage: `train` or `inference`.
        snapshot: The snapshot checked.
        dataset: The dataset's contract name.
        findings: One per rule that applies to the stage.
        decision: `passed`, `passed_with_warnings`, `rows_quarantined`,
            `failed` or `quarantined`.
        rows_in: Rows before the gate.
        rows_out: Rows that continue.
    """

    stage: str
    snapshot: str
    dataset: str
    findings: tuple[Finding, ...]
    decision: str
    rows_in: int
    rows_out: int

    def encode(self) -> dict[str, Any]:
        """Converts the report to plain data.

        Returns:
            A dict with the stage, `snapshot`, dataset, decision, row counts
            as `rows.{received, used}` and the `Finding.encode` results.
        """
        return {
            "stage": self.stage,
            "snapshot": self.snapshot,
            "dataset": self.dataset,
            "decision": self.decision,
            "rows": {"received": self.rows_in, "used": self.rows_out},
            "findings": [finding.encode() for finding in self.findings],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Screening:
    """The data that may continue, what was held back, and the report.

    Attributes:
        frame: The rows that continue, keeping their original positions as
            index labels.
        quarantined: The rows removed by `quarantine` rules, with the same
            labels.
        report: The gate report.
    """

    frame: pandas.DataFrame
    quarantined: pandas.DataFrame
    report: Assessment


class Check(abc.ABC):
    """A check with a declared failure policy.

    Attributes:
        name: The rule's name, reported in its findings.
        policy: What a violation means.
        stages: The stages the rule applies to.
    """

    name = "rule"

    def __init__(
        self,
        policy: Severity = Severity.FAIL,
        stages: Collection[Stage] = BOTH,
    ) -> None:
        """Initializes the rule.

        Args:
            policy: What a violation means.
            stages: The stages the rule applies to.
        """
        self.policy = Severity(policy)
        self.stages = frozenset(stages)

    @abc.abstractmethod
    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,
        contract: snapshot.Contract,
    ) -> Finding:
        """Checks the data.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record.
            contract: What the consumer expects.

        Returns:
            The rule's finding.
        """

    def judge(self, ok: bool, detail: str) -> Finding:
        """Builds a finding about the dataset as a whole.

        Args:
            ok: Whether the dataset satisfies the rule.
            detail: Human-readable explanation.

        Returns:
            A finding with no rows, and one violation when `ok` is false.
        """
        return Finding(
            rule=self.name,
            policy=self.policy,
            passed=ok,
            violations=0 if ok else 1,
            granular=False,
            rows=(),
            detail=detail,
        )

    def pinpoint(self, bad: pandas.Series, detail: str) -> Finding:
        """Builds a finding about the rows where `bad` is true.

        Args:
            bad: Boolean series, one entry per row in position order; true
                marks a violating row.
            detail: Human-readable explanation.

        Returns:
            A row-level finding that passes if no row is marked, with the
            positions of the marked rows in ascending order.
        """
        rows = tuple(int(i) for i in bad.to_numpy().nonzero()[0])
        return Finding(
            rule=self.name,
            policy=self.policy,
            passed=not rows,
            violations=len(rows),
            granular=True,
            rows=rows,
            detail=detail,
        )


class Schema(Check):
    """The observed schema equals the contract's."""

    name = "schema"

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,
    ) -> Finding:
        """Compares the frame's schema with the contract's.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects.

        Returns:
            A dataset-level finding that passes when `contract.mismatches` is
            empty; its detail lists up to five mismatches.
        """
        problems = contract.mismatches(frame)
        return self.judge(not problems, "; ".join(problems[:5]))


class Freshness(Check):
    """The data is not older than the contract allows."""

    name = "freshness"

    def evaluate(
        self,
        frame: pandas.DataFrame,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        record: snapshot.Record,
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks the snapshot's age against the contract's limit.

        Args:
            frame: The data. Not used.
            record: Its snapshot record.
            contract: What the consumer expects. Not used.

        Returns:
            A dataset-level finding that fails only when the record's freshness
            is `stale`; its detail gives the age and the limit.
        """
        stale = record.freshness == snapshot.STALE
        return self.judge(
            not stale,
            f"{record.age:.0f}s old, limit {record.staleness}s",
        )


class Rows(Check):
    """The dataset has at least `minimum` rows."""

    name = "min_rows"

    def __init__(self, minimum: int, **options: Any) -> None:
        """Initializes the rule.

        Args:
            minimum: Fewest acceptable rows.
            **options: `policy` and `stages` (see `Check`).
        """
        super().__init__(**options)
        self.minimum = minimum

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks the number of rows.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects. Not used.

        Returns:
            A dataset-level finding that passes when the frame has at least
            `minimum` rows.
        """
        return self.judge(
            len(frame) >= self.minimum,
            f"{len(frame)} rows, need {self.minimum}",
        )


class Nulls(Check):
    """At most `maximum` of a column is null."""

    name = "null_fraction"

    def __init__(self, column: str, maximum: float, **options: Any) -> None:
        """Initializes the rule.

        Args:
            column: Column to check.
            maximum: Largest acceptable fraction of nulls (0 to 1).
            **options: `policy` and `stages` (see `Check`).
        """
        super().__init__(**options)
        self.column = column
        self.maximum = maximum

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks the fraction of nulls in the column.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects. Not used.

        Returns:
            A dataset-level finding that passes when the null fraction is at
            most `maximum`. A missing column fails, and so does an empty
            frame (its fraction counts as 1.0) unless `maximum` is 1 or more.
        """
        if self.column not in frame.columns:
            return self.judge(ok=False, detail=f"no column {self.column}")
        fraction = (
            float(frame[self.column].isna().mean()) if len(frame) else 1.0
        )
        return self.judge(
            fraction <= self.maximum,
            f"{self.column}: {fraction:.3f} null, limit {self.maximum}",
        )


class Complete(Check):
    """No row has a null in the column."""

    name = "no_nulls"

    def __init__(self, column: str, **options: Any) -> None:
        """Initializes the rule.

        Args:
            column: Column that must be complete.
            **options: `policy` and `stages` (see `Check`).
        """
        super().__init__(**options)
        self.column = column

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks that the column has no nulls.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects. Not used.

        Returns:
            A row-level finding marking each row with a null in the column, or a
            failing dataset-level finding if the column is missing.
        """
        if self.column not in frame.columns:
            return self.judge(ok=False, detail=f"no column {self.column}")
        return self.pinpoint(
            frame[self.column].isna().reset_index(drop=True),
            f"null {self.column}",
        )


class Keys(Check):
    """The contract's key columns identify rows (repeats are violations)."""

    name = "unique_key"

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,
    ) -> Finding:
        """Checks that no key repeats.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects.

        Returns:
            A row-level finding marking each row whose key columns repeat an
            earlier row (the first occurrence is not marked), or a failing
            dataset-level finding if the contract has no key columns or the
            frame lacks one.
        """
        keys = list(contract.keys)
        if not keys or any(k not in frame.columns for k in keys):
            return self.judge(ok=False, detail="no usable key columns")
        repeated = frame.duplicated(subset=keys, keep="first")
        return self.pinpoint(
            repeated.reset_index(drop=True), f"repeated key {keys}"
        )


class Range(Check):
    """Values of a numeric column lie in `[minimum, maximum]`."""

    name = "range"

    def __init__(
        self,
        column: str,
        minimum: float | None = None,
        maximum: float | None = None,
        **options: Any,
    ) -> None:
        """Initializes the rule.

        Args:
            column: Numeric column.
            minimum: Smallest acceptable value, if any.
            maximum: Largest acceptable value, if any.
            **options: `policy` and `stages` (see `Check`).
        """
        super().__init__(**options)
        self.column = column
        self.minimum = minimum
        self.maximum = maximum

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks that values lie within the bounds, which are inclusive.

        Nulls and values that are not numeric are not marked; nulls are
        left to the null rules.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects. Not used.

        Returns:
            A row-level finding marking each numeric value outside the
            bounds, or a failing dataset-level finding if the column is
            missing.
        """
        if self.column not in frame.columns:
            return self.judge(ok=False, detail=f"no column {self.column}")
        values = pandas.to_numeric(frame[self.column], errors="coerce")
        bad = pandas.Series(data=False, index=values.index)
        if self.minimum is not None:
            bad |= values < self.minimum
        if self.maximum is not None:
            bad |= values > self.maximum
        return self.pinpoint(
            bad.reset_index(drop=True),
            f"{self.column} outside [{self.minimum}, {self.maximum}]",
        )


class Membership(Check):
    """Values of a column belong to a declared set."""

    name = "allowed_values"

    def __init__(
        self, column: str, allowed: Sequence[Any], **options: Any
    ) -> None:
        """Initializes the rule.

        Args:
            column: Column to check.
            allowed: The acceptable values.
            **options: `policy` and `stages` (see `Check`).
        """
        super().__init__(**options)
        self.column = column
        self.allowed = tuple(allowed)

    def evaluate(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
        contract: snapshot.Contract,  # noqa: ARG002 -- overrides Check.evaluate, whose signature every rule shares
    ) -> Finding:
        """Checks that values belong to the declared set.

        Nulls are not marked; they are left to the null rules.

        Args:
            frame: The data, indexed by row position from 0.
            record: Its snapshot record. Not used.
            contract: What the consumer expects. Not used.

        Returns:
            A row-level finding marking each non-null value not in
            `allowed`, or a failing dataset-level finding if the column is
            missing.
        """
        if self.column not in frame.columns:
            return self.judge(ok=False, detail=f"no column {self.column}")
        column = frame[self.column]
        bad = (~column.isin(self.allowed)) & column.notna()
        return self.pinpoint(
            bad.reset_index(drop=True),
            f"{self.column} not in {list(self.allowed)}",
        )


class Gate:
    """Applies rules to a snapshot and acts on each rule's policy.

    Attributes:
        rules: The rules, in order; a run evaluates those that apply to its
            stage.
        store: Where reports and quarantined rows are written, if anywhere.
    """

    def __init__(
        self,
        rules: Sequence[Check],
        store: objectstore.Depot | None = None,
    ) -> None:
        """Initializes the gate.

        Args:
            rules: The rules, evaluated in order.
            store: Where reports and quarantined rows are written. Without
                it nothing is persisted, and a quarantine of a whole
                snapshot is not remembered.

        Raises:
            ConfigError: If there are no rules.
        """
        if not rules:
            raise errors.ConfigError("a gate needs at least one rule")
        self.rules = tuple(rules)
        self.store = store

    def locate(self, identifier: str) -> str:
        """Names the object that records a whole-snapshot quarantine.

        Args:
            identifier: The quarantined snapshot.

        Returns:
            The store key of the marker.
        """
        return f"{QUARANTINE}/{identifier}/{MARKER}"

    def release(self, identifier: str) -> None:
        """Lifts a whole-snapshot quarantine (an explicit human decision).

        Does nothing if the gate has no store.

        Args:
            identifier: The snapshot whose marker is removed.
        """
        if self.store is not None:
            logger.info("releasing the quarantine of %s", identifier)
            self.store.delete(self.locate(identifier))

    def run(
        self,
        frame: pandas.DataFrame,
        record: snapshot.Record,
        contract: snapshot.Contract,
        stage: Stage,
    ) -> Screening:
        """Checks the data for a stage.

        Args:
            frame: The data read.
            record: Its snapshot record.
            contract: What the consumer expects.
            stage: `train` or `inference`.

        Returns:
            The rows that may continue, the rows held back, and the report.
            Both frames keep the original row positions as index labels.
            The report is also written to the store, if there is one.

        Raises:
            GateError: If a `fail` rule is violated, or a dataset
                level `quarantine` rule is (or the snapshot was quarantined
                before).
        """
        stage = Stage(stage)
        applicable = [rule for rule in self.rules if stage in rule.stages]
        if self.store is not None and self.store.exists(
            self.locate(record.identifier)
        ):
            report = Assessment(
                stage=stage.value,
                snapshot=record.identifier,
                dataset=record.dataset,
                findings=(),
                decision="quarantined",
                rows_in=len(frame),
                rows_out=0,
            )
            logger.info("gate on %s: quarantined before", record.identifier)
            raise GateError(
                f"snapshot {record.identifier} is quarantined",
                report,
                quarantined=True,
            )
        findings = tuple(
            rule.evaluate(frame.reset_index(drop=True), record, contract)
            for rule in applicable
        )
        stops, holds, removed, decision = self.decide(findings)
        kept = frame.reset_index(drop=True).drop(index=removed)
        held = frame.reset_index(drop=True).iloc[removed]
        report = Assessment(
            stage=stage.value,
            snapshot=record.identifier,
            dataset=record.dataset,
            findings=findings,
            decision=decision,
            rows_in=len(frame),
            rows_out=0 if stops or holds else len(kept),
        )
        logger.info("gate on %s: %s", record.identifier, decision)
        self.persist(report, held, whole=bool(holds))
        if stops:
            raise GateError(
                "; ".join(f"{f.rule}: {f.detail}" for f in stops), report
            )
        if holds:
            raise GateError(
                "snapshot quarantined: "
                + "; ".join(f"{f.rule}: {f.detail}" for f in holds),
                report,
                quarantined=True,
            )
        return Screening(frame=kept, quarantined=held, report=report)

    def decide(
        self, findings: tuple[Finding, ...]
    ) -> tuple[list[Finding], list[Finding], list[int], str]:
        """Sorts the failed findings and chooses the report's decision word.

        Args:
            findings: The findings of the applicable rules.

        Returns:
            The failed findings whose policy is `fail` (stops), the failed
            dataset-level `quarantine` findings (holds), the positions of
            rows removed by row-level `quarantine` findings, and the
            decision: `failed` if any finding stops the run, else
            `quarantined` if any holds the snapshot, else `rows_quarantined`
            if rows were removed, else `passed_with_warnings` if any finding
            failed, else `passed`.
        """
        failed = [f for f in findings if not f.passed]
        stops = [f for f in failed if f.policy is Severity.FAIL]
        holds = [
            f
            for f in failed
            if f.policy is Severity.QUARANTINE and not f.granular
        ]
        removed = sorted(
            {
                row
                for f in failed
                if f.policy is Severity.QUARANTINE and f.granular
                for row in f.rows
            }
        )
        if stops:
            decision = "failed"
        elif holds:
            decision = "quarantined"
        elif removed:
            decision = "rows_quarantined"
        else:
            decision = "passed_with_warnings" if failed else "passed"
        return stops, holds, removed, decision

    def persist(
        self,
        report: Assessment,
        held: pandas.DataFrame,
        whole: bool,
    ) -> None:
        """Writes the report, quarantined rows and the snapshot marker.

        Does nothing if the gate has no store. The report goes to
        `quality/<snapshot id>-<stage>.json`, any held rows to
        `quarantine/<snapshot id>/rows-<stage>.csv`, and, for a
        whole-snapshot quarantine, the marker from `locate`.

        Args:
            report: The gate report.
            held: The rows removed from the data.
            whole: Whether to write the whole-snapshot marker.
        """
        if self.store is None:
            return
        body = json.dumps(report.encode(), indent=2, sort_keys=True).encode()
        self.store.put(f"{QUALITY}/{report.snapshot}-{report.stage}.json", body)
        if len(held):
            self.store.put(
                f"{QUARANTINE}/{report.snapshot}/rows-{report.stage}.csv",
                held.to_csv(index=False).encode(),
            )
        if whole:
            marker = {"snapshot_id": report.snapshot, "stage": report.stage}
            self.store.put(
                self.locate(report.snapshot),
                json.dumps(marker, sort_keys=True).encode(),
            )
