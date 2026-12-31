"""The outcome of a release evaluation and its readiness summary."""

from collections.abc import Mapping
import dataclasses
import json
import logging
import types
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import evaluation
from scmle.contracts import evidence
from scmle.contracts import records
from scmle.evaluation.release.assessment import Assessment
from scmle.evaluation.release.finding import Finding
from scmle.evaluation.release.finding import Kind
from scmle.evaluation.release.finding import Readiness
from scmle.evaluation.release.finding import Tally
from scmle.evaluation.release.gating import Assurance
from scmle.evaluation.release.gating import Gating

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scorecard:
    """Machine-readable readiness summary derived from release findings.

    The summary intentionally contains counts rather than duplicating the
    findings. Callers can use it for release dashboards and automation, then
    retain ``Verdict`` as the detailed evidence-backed record.

    Attributes:
        task: Task type the policy applies to.
        policy: Schema version of the evaluated policy.
        status: Blocked when any blocking finding failed, otherwise ready.
        total_findings: Number of findings.
        passed_findings: Number of passed findings.
        failed_findings: Number of failed findings.
        findings: Number of findings that are blocking gates.
        failures: Number of failed blocking findings.
        warnings: Number of failed non-blocking findings.
        kinds: Counts for every finding kind, keyed by the kind's
            value; stored as a read-only mapping.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    task: str
    policy: int
    status: Readiness
    total_findings: int
    passed_findings: int
    failed_findings: int
    findings: int
    failures: int
    warnings: int
    kinds: Mapping[str, Tally]

    def __post_init__(self) -> None:
        """Validates summary counts, status, and kind coverage.

        Raises:
            ValueError: If `task` is not a string or is blank,
                `policy` is not a non-negative integer, a
                count is negative, the counts are
                inconsistent with one another, `status` does not match
                `failures`, `kinds` does not cover every
                finding kind, or its totals differ from the aggregate counts.
            TypeError: If `status` is not a `Readiness`, a count is not
                an integer, or `kinds` is not a mapping of strings
                to `Tally`.
        """
        task: object = self.task  # may be a non-string at runtime
        if not isinstance(task, str) or not task.strip():
            raise errors.InputError("task must not be empty")
        version: object = self.policy  # may be non-int
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version < 0
        ):
            raise errors.InputError(
                "policy_schema_version must be non-negative"
            )
        if not isinstance(self.status, Readiness):
            raise errors.KindError("status must be Readiness")
        values = {
            "total_findings": self.total_findings,
            "passed_findings": self.passed_findings,
            "failed_findings": self.failed_findings,
            "blocking_findings": self.findings,
            "blocking_failures": self.failures,
            "non_blocking_failures": self.warnings,
        }
        Tally.check(values)
        if self.total_findings != self.passed_findings + self.failed_findings:
            raise errors.InputError(
                "total_findings must equal passed plus failed"
            )
        if self.failed_findings != (self.failures + self.warnings):
            raise errors.InputError(
                "failed_findings must equal blocking plus non-blocking failures"
            )
        if self.failures > self.findings:
            raise errors.InputError(
                "blocking_failures must not exceed blocking_findings"
            )
        expected = Readiness.BLOCKED if self.failures else Readiness.READY
        if self.status is not expected:
            raise errors.InputError("status does not match blocking_failures")
        self.exhaustive(self.kinds)
        object.__setattr__(
            self,
            "kinds",
            types.MappingProxyType(dict(self.kinds)),
        )
        combined = Tally(
            total=self.total_findings,
            passed=self.passed_findings,
            failed=self.failed_findings,
            blocking=self.findings,
            failures=self.failures,
        )
        parts = list(self.kinds.values())
        if combined != Tally(
            total=sum(item.total for item in parts),
            passed=sum(item.passed for item in parts),
            failed=sum(item.failed for item in parts),
            blocking=sum(item.blocking for item in parts),
            failures=sum(item.failures for item in parts),
        ):
            raise errors.InputError(
                "aggregate counts do not match counts_by_kind"
            )

    @staticmethod
    def exhaustive(kinds: Any) -> None:
        """Checks that the counts cover every finding kind and only those.

        Args:
            kinds: The candidate mapping from kind value to counts.

        Raises:
            TypeError: If it is not a mapping of strings to `Tally`.
            ValueError: If its keys are not exactly the finding kinds.
        """
        if not isinstance(kinds, Mapping):
            logger.debug("refused kind counts: not a mapping")
            raise errors.KindError("counts_by_kind must be a mapping")
        if set(kinds) != {kind.value for kind in Kind}:
            logger.debug("refused kind counts: not every finding kind")
            raise errors.InputError(
                "counts_by_kind must contain every finding kind"
            )
        if not all(
            isinstance(kind, str) and isinstance(counts, Tally)
            for kind, counts in kinds.items()
        ):
            logger.debug("refused kind counts: not strings to Tally")
            raise errors.KindError("counts_by_kind must map strings to Tally")

    def encode(self) -> dict[str, Any]:
        """Returns deterministic JSON-compatible readiness data.

        Returns:
            A mapping of the summary's fields, with the status as its value
            and the per-kind counts as mappings in sorted kind order, in
            the current layout.
        """
        return {
            "task": self.task,
            "policy": self.policy,
            "status": self.status.value,
            "blockers": self.failures,
            "warnings": self.warnings,
            "kinds": {
                kind: self.kinds[kind].encode() for kind in sorted(self.kinds)
            },
            "findings": {
                "total": self.total_findings,
                "passed": self.passed_findings,
                "failed": self.failed_findings,
                "blocking": self.findings,
            },
        }

    def canonize(self) -> str:
        """Returns stable JSON suitable for release automation.

        Returns:
            The `encode` record as compact JSON with sorted keys and ASCII
            only.
        """
        return json.dumps(
            self.encode(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """Immutable outcome of evaluating one policy and its supplied evidence.

    Attributes:
        task: Task type the policy applies to.
        policy: Schema version of the evaluated policy.
        passed: Whether no blocking finding failed.
        findings: Every finding, in the order produced.
        reasons: The reasons of the failed blocking findings, in
            the order of `findings`.
        assurance: The default release gates' record (rulings, opt-outs
            and claims), None when they were not applied.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    task: str
    policy: int
    passed: bool
    findings: tuple[Finding, ...]
    reasons: tuple[str, ...]
    assurance: Assurance | None = None

    def __post_init__(self) -> None:
        """Ensures the aggregate outcome agrees with its findings.

        Raises:
            ValueError: If `task` is not a string or is blank,
                `policy` is negative, `reasons`
                differs from the reasons of the failed blocking findings,
                or `passed` disagrees with them.
            TypeError: If `passed` is not a bool, `findings` is not a tuple
                of `Finding`, `reasons` is not a tuple, or `assurance` is
                neither an `Assurance` nor None.
        """
        task: object = self.task  # may be a non-string at runtime
        if not isinstance(task, str) or not task.strip():
            raise errors.InputError("task must not be empty")
        if self.policy < 0:
            raise errors.InputError(
                "policy_schema_version must not be negative"
            )
        if not isinstance(self.passed, bool):
            raise errors.KindError("passed must be bool")
        if not isinstance(self.findings, tuple):
            raise errors.KindError("findings must be a tuple")
        if not all(isinstance(item, Finding) for item in self.findings):
            raise errors.KindError("findings must contain Finding values")
        if not isinstance(self.reasons, tuple):
            raise errors.KindError("blocking_reasons must be a tuple")
        expected = tuple(
            item.reason
            for item in self.findings
            if not item.passed and item.blocking
        )
        if self.reasons != expected:
            raise errors.InputError("blocking_reasons do not match findings")
        if self.passed != (not expected):
            raise errors.InputError("passed does not match blocking findings")
        if self.assurance is not None and not isinstance(
            self.assurance, Assurance
        ):
            raise errors.KindError("assurance must be Assurance or None")

    @property
    def blocked(self) -> bool:
        """Whether at least one failed blocking finding prevents release."""
        return not self.passed

    @classmethod
    def collect(
        cls,
        *,
        task: str,
        policy: int,
        findings: list[Finding],
        assurance: Assurance | None = None,
    ) -> "Verdict":
        """Builds the verdict that a set of findings determines.

        Args:
            task: Task type the policy applies to.
            policy: Schema version of the evaluated policy.
            findings: Every finding, in any order.
            assurance: The default release gates' record, if applied.

        Returns:
            The verdict with the findings sorted by kind, name and reason,
            failing when any blocking finding failed.
        """
        ordered = tuple(
            sorted(
                findings,
                key=lambda item: (item.kind.value, item.name, item.reason),
            )
        )
        reasons = tuple(
            item.reason for item in ordered if not item.passed and item.blocking
        )
        return cls(
            task=task,
            policy=policy,
            passed=not reasons,
            findings=ordered,
            reasons=reasons,
            assurance=assurance,
        )

    @classmethod
    def assess(
        cls,
        policy: evaluation.Criteria,
        metrics: Mapping[str, Any],
        diagnostics: Mapping[str, Any],
        index: evidence.Index | None,
        *,
        gating: Gating | None = None,
    ) -> "Verdict":
        """Evaluates supplied release outputs against a declared policy.

        Fairness is decided by the default fairness gate (`gating`), which
        holds AIF360's audited gaps to `fairness.parity`,
        `fairness.opportunity` and `fairness.impact`; a policy that still
        declares its own release fairness gates is refused.

        Args:
            policy: Complete task-aware metric, diagnostic, explanation, and
                release-gate declaration.
            metrics: Computed metric values keyed by metric name.
            diagnostics: Diagnostic reports keyed by diagnostic name.
            index: Evidence index to look the references declared in
                ``policy`` up in; None or any other type blocks release when
                the policy declares any reference.
            gating: The default release gate set and the run's coverage
                matrix (plan/research/ml_testing.md section 3.2); its
                findings join the policy's and its record is kept in
                `assurance`. None applies no default gate.

        Returns:
            An immutable evaluation. A `policy` that is not an
            ``Criteria`` yields a blocked evaluation with task
            ``"unknown"`` and one input finding. Otherwise a warning
            diagnostic may produce a failed finding without blocking.
            Unsupported inputs, failed blocking gates, and missing or
            unaccepted evidence always block. A required explanation quality
            measure with no threshold in the policy raises `ValueError`.
        """
        supplied: object = policy  # callers may pass any object
        if not isinstance(supplied, evaluation.Criteria):
            logger.debug("refused release policy: not a Criteria")
            finding = Finding.unreadable(
                "policy", "unsupported evaluation policy"
            )
            return cls(
                task="unknown",
                policy=0,
                passed=False,
                findings=(finding,),
                reasons=(finding.reason,),
            )
        assessment = Assessment(
            policy=policy,
            metrics=metrics,
            diagnostics=diagnostics,
            index=index,
        )
        outcome = cls.collect(
            task=policy.task.value,
            policy=policy.schema_version,
            findings=[
                *assessment.screen(),
                *assessment.attest(),
                *(gating.findings() if gating is not None else ()),
            ],
            assurance=gating.assurance() if gating is not None else None,
        )
        logger.info(
            "release verdict for task %s: %d findings, %d blocking failures",
            outcome.task,
            len(outcome.findings),
            len(outcome.reasons),
        )
        return outcome

    def block(self, finding: Finding) -> "Verdict":
        """Returns this verdict with one more failed blocking finding.

        Args:
            finding: The failed blocking finding to add.

        Returns:
            A blocked verdict holding every finding of this one and
            `finding`, sorted by kind, name and reason.
        """
        return self.collect(
            task=self.task,
            policy=self.policy,
            findings=[*self.findings, finding],
            assurance=self.assurance,
        )

    def encode(self) -> dict[str, Any]:
        """Returns a deterministic JSON-compatible release outcome.

        Returns:
            A mapping with the task, schema version, pass and blocked
            flags, blocking reasons, findings as mappings, and the
            readiness summary as a mapping; the default gates' record
            appears under `assurance` when they were applied.
        """
        readiness = self.tally()
        record: records.Layout = {
            "task": self.task,
            "policy": self.policy,
            "passed": self.passed,
            "blocked": self.blocked,
            "blockers": list(self.reasons),
            "findings": [item.encode() for item in self.findings],
            "readiness": readiness.encode(),
        }
        if self.assurance is not None:
            record["assurance"] = self.assurance.encode()
        return record

    def canonize(self) -> str:
        """Returns stable JSON suitable for release evidence storage.

        Returns:
            The `encode` record as compact JSON with sorted keys and ASCII
            only.
        """
        return json.dumps(
            self.encode(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )

    def tally(self) -> Scorecard:
        """Returns deterministic readiness counts derived from findings.

        Returns:
            The summary, with overall counts and counts for every finding
            kind.
        """
        counts: dict[str, Tally] = {}
        for kind in Kind:
            matching = tuple(
                item for item in self.findings if item.kind is kind
            )
            counts[kind.value] = Tally(
                total=len(matching),
                passed=sum(item.passed for item in matching),
                failed=sum(not item.passed for item in matching),
                blocking=sum(item.blocking for item in matching),
                failures=sum(
                    not item.passed and item.blocking for item in matching
                ),
            )
        passed = sum(item.passed for item in self.findings)
        failed = len(self.findings) - passed
        blocking = sum(item.blocking for item in self.findings)
        failures = sum(
            not item.passed and item.blocking for item in self.findings
        )
        return Scorecard(
            task=self.task,
            policy=self.policy,
            status=(Readiness.BLOCKED if failures else Readiness.READY),
            total_findings=len(self.findings),
            passed_findings=passed,
            failed_findings=failed,
            findings=blocking,
            failures=failures,
            warnings=failed - failures,
            kinds=counts,
        )
