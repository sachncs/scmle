"""Applies a declared policy's gates to the supplied release outputs."""

from collections.abc import Mapping
import dataclasses
import logging
import math
from numbers import Real
from typing import Any

from scmle.contracts import errors
from scmle.contracts import evaluation
from scmle.contracts import evidence
from scmle.evaluation.release.finding import Finding
from scmle.evaluation.release.finding import Kind

logger = logging.getLogger(__name__)

# The quality record's score keys before version 2 (explainability.quality).
SCORES = {"stability": "stability_score", "fidelity": "fidelity_score"}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """A declared policy and the release outputs it is applied to.

    Attributes:
        policy: The declared evaluation policy.
        metrics: Computed metric values keyed by metric name.
        diagnostics: Diagnostic reports keyed by diagnostic name.
        index: Evidence index to look the policy's references up in; None or
            any other type counts as missing evidence.
    """

    policy: evaluation.Criteria
    metrics: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    diagnostics: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    index: evidence.Index | None = None

    def citations(self) -> tuple[str, ...]:
        """Returns every evidence reference the policy declares, sorted.

        References are collected from the release policy, metric
        declarations, diagnostic gates and explanation policy; a declared
        release fairness gate is refused (`retire`), so its references are
        not collected. Duplicate references are evaluated once because one
        accepted evidence record can support several declarations.

        Returns:
            The unique references, sorted.
        """
        policy = self.policy
        references = set(policy.release.evidence)
        for metric in policy.metrics:
            references.update(metric.evidence)
        for gate in policy.release.diagnostics:
            references.update(gate.evidence)
        references.update(policy.explanations.evidence)
        return tuple(sorted(references))

    def declared(self) -> set[str]:
        """Returns the names of the metrics the policy declares.

        Returns:
            The declared metric names.
        """
        return {metric.name for metric in self.policy.metrics}

    def judge(self, gate: evaluation.Hurdle) -> Finding:
        """Applies one metric gate to the supplied metric values.

        Args:
            gate: The declared gate for one metric.

        Returns:
            The finding for the gate: failed and blocking when the metric is
            undeclared, missing, not a finite number, or misses its threshold.
        """
        name = gate.metric
        threshold = gate.threshold
        if name not in self.declared():
            return Finding(
                kind=Kind.METRIC,
                name=name,
                passed=False,
                blocking=True,
                reason=f"metric '{name}' is unsupported or undeclared",
                expected=threshold,
            )
        if name not in self.metrics:
            return Finding(
                kind=Kind.METRIC,
                name=name,
                passed=False,
                blocking=True,
                reason=f"metric '{name}' is missing",
                expected=threshold,
            )
        value = self.metrics[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            return Finding(
                kind=Kind.METRIC,
                name=name,
                passed=False,
                blocking=True,
                reason=f"metric '{name}' has an unsupported value",
                expected=threshold,
            )
        observed = float(value)
        if not math.isfinite(observed):
            return Finding(
                kind=Kind.METRIC,
                name=name,
                passed=False,
                blocking=True,
                reason=f"metric '{name}' is non-finite",
                observed=observed,
                expected=threshold,
            )
        direction: object = gate.direction  # may be a raw value at runtime
        if isinstance(direction, evaluation.Orientation):
            passed = direction.passes(observed, threshold)
            operator = direction.operator
        else:
            passed = False
            operator = "?"
        result = "passed" if passed else "failed"
        return Finding(
            kind=Kind.METRIC,
            name=name,
            passed=passed,
            blocking=True,
            reason=f"metric '{name}' {result}: {observed:g} "
            f"{operator} {threshold:g}",
            observed=observed,
            expected=threshold,
        )

    def referenced(self, reference: str) -> Finding:
        """Checks one evidence reference the policy requires.

        Args:
            reference: The required evidence reference.

        Returns:
            A passed finding when the record passed and was accepted, otherwise
            a failed blocking finding.
        """
        record = (
            self.index.records.get(reference)
            if isinstance(self.index, evidence.Index)
            else None
        )
        observed: float | str | None
        if record is None:
            reason = f"required evidence '{reference}' is missing"
            observed = None
        elif (
            record.result is evidence.Outcome.PASS
            and record.decision is evidence.Disposition.ACCEPTED
        ):
            reason = f"required evidence '{reference}' is accepted"
            observed = "pass:accepted"
        else:
            reason = (
                f"required evidence '{reference}' is not accepted: "
                f"{record.result.value}:{record.decision.value}"
            )
            observed = f"{record.result.value}:{record.decision.value}"
        return Finding(
            kind=Kind.EVIDENCE,
            name=reference,
            passed=record is not None
            and record.result is evidence.Outcome.PASS
            and record.decision is evidence.Disposition.ACCEPTED,
            blocking=True,
            reason=reason,
            observed=observed,
            expected="pass:accepted",
            evidence=(reference,),
        )

    def retire(self) -> list[Finding]:
        """Refuses the release fairness gates a policy still declares.

        The default fairness gate (`gating.Gating`) holds AIF360's audited
        gaps, with their intervals, to `fairness.parity`,
        `fairness.opportunity` and `fairness.impact`; a declared gate that
        held a point value from a fairness report to its own bound would
        duplicate it, so it is refused, never applied.

        Returns:
            One failed blocking fairness finding per declared gate.
        """
        return [
            Finding(
                kind=Kind.FAIRNESS,
                name=gate.metric,
                passed=False,
                blocking=True,
                reason=(
                    f"release fairness gate '{gate.metric}' is refused: the "
                    "default fairness gate decides fairness from the AIF360 "
                    "audit (fairness.parity, fairness.opportunity, "
                    "fairness.impact)"
                ),
            )
            for gate in self.policy.release.fairness
        ]

    def screen(self) -> list[Finding]:
        """Applies the policy's metric, diagnostic and explanation gates.

        An input that is not a mapping is read as empty and adds a blocking
        input finding.

        Returns:
            The input findings, one finding per undeclared metric, then the
            findings of the metric, diagnostic and explanation gates, then
            one refusal per declared release fairness gate (`retire`).
        """
        findings: list[Finding] = []
        inputs: dict[str, Mapping[str, Any]] = {}
        for name, value, label in (
            ("metric_values", self.metrics, "metric values"),
            ("diagnostic_reports", self.diagnostics, "diagnostic reports"),
        ):
            supplied: object = value  # callers may pass any object
            if isinstance(supplied, Mapping):
                inputs[name] = value
                continue
            logger.debug("release input %s is not a mapping", name)
            inputs[name] = {}
            findings.append(
                Finding.unreadable(
                    name, f"{label} are unsupported; expected a mapping"
                )
            )
        readable = dataclasses.replace(
            self,
            metrics=inputs["metric_values"],
            diagnostics=inputs["diagnostic_reports"],
        )
        declared = self.declared()
        findings.extend(
            Finding.unreadable(
                str(name),
                f"metric '{name}' is not declared by the evaluation policy",
            )
            for name in sorted(readable.metrics, key=str)
            if name not in declared
        )
        findings.extend(
            readable.judge(gate) for gate in self.policy.release.metrics
        )
        diagnostics = Diagnostics(reports=readable.diagnostics)
        findings.extend(
            diagnostics.adjudge(gate)
            for gate in self.policy.release.diagnostics
        )
        findings.extend(diagnostics.explain(self.policy.explanations))
        findings.extend(self.retire())
        return findings

    def attest(self) -> list[Finding]:
        """Checks every evidence reference the policy declares.

        Returns:
            One finding per reference, plus a blocking input finding when
            there is a reference and the index is not an index.
        """
        references = self.citations()
        findings = [self.referenced(reference) for reference in references]
        if references and not isinstance(self.index, evidence.Index):
            logger.debug("release evidence index is missing or unsupported")
            findings.append(
                Finding(
                    kind=Kind.INPUT,
                    name="evidence_index",
                    passed=False,
                    blocking=True,
                    reason="evidence index is unsupported or missing",
                    expected="Index",
                )
            )
        return findings


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Diagnostics:
    """The diagnostic reports a release is judged on.

    Attributes:
        reports: Diagnostic reports keyed by diagnostic name.
    """

    reports: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @staticmethod
    def ruling(report: Mapping[str, Any]) -> Any:
        """Reads the pass verdict a diagnostic report carries.

        Args:
            report: A non-empty diagnostic report.

        Returns:
            The value of the first of `passed`, `pass`, `ok` and `failed`
            found (negated for `failed`); otherwise the `status` read as a
            pass when it is one of pass, passed, ok or success; None when
            there is no verdict.
        """
        verdict = None
        for key in ("passed", "pass", "ok", "failed"):
            if key in report:
                verdict = report[key]
                if key == "failed":
                    verdict = not verdict
                break
        if "status" in report and verdict is None:
            verdict = report["status"]
            if isinstance(verdict, str):
                verdict = verdict.lower() in {
                    "pass",
                    "passed",
                    "ok",
                    "success",
                }
        return verdict

    def adjudge(self, gate: evaluation.Requirement) -> Finding:
        """Applies one diagnostic gate to the diagnostic reports.

        Args:
            gate: The declared gate for one diagnostic.

        Returns:
            The finding for the gate. Blocking when the gate's action blocks,
            and always blocking when the report is unsupported or its verdict is
            not a bool.
        """
        name = gate.name
        report = self.reports.get(name)
        blocking = gate.action is evaluation.Remedy.BLOCK
        if report is None:
            return Finding(
                kind=Kind.DIAGNOSTIC,
                name=name,
                passed=False,
                blocking=blocking,
                reason=f"diagnostic '{name}' is missing",
                expected="report without error",
                evidence=gate.evidence,
            )
        if not isinstance(report, Mapping) or not report:
            return Finding(
                kind=Kind.DIAGNOSTIC,
                name=name,
                passed=False,
                blocking=True,
                reason=f"diagnostic '{name}' has an unsupported report",
                expected="non-empty mapping",
                evidence=gate.evidence,
            )
        failed = False
        reason = f"diagnostic '{name}' is present"
        if report.get("error") not in (None, "", False):
            failed = True
            reason = f"diagnostic '{name}' reported an error"
        elif report.get("available") is False:
            failed = True
            reason = f"diagnostic '{name}' is unavailable"
        else:
            verdict = self.ruling(report)
            if verdict is not None and not isinstance(verdict, bool):
                return Finding(
                    kind=Kind.DIAGNOSTIC,
                    name=name,
                    passed=False,
                    blocking=True,
                    reason=f"diagnostic '{name}' has an unsupported verdict",
                    expected="boolean pass verdict",
                    evidence=gate.evidence,
                )
            if verdict is False:
                failed = True
                reason = f"diagnostic '{name}' reported failure"
            elif verdict is None and gate.decisive:
                failed = True
                reason = f"diagnostic '{name}' reported no verdict"

        return Finding(
            kind=Kind.DIAGNOSTIC,
            name=name,
            passed=not failed,
            blocking=blocking,
            reason=reason,
            expected="report without error",
            evidence=gate.evidence,
        )

    @staticmethod
    def grade(report: Any, field: str) -> float | None:
        """Returns one finite quality score from an explanation report.

        Args:
            report: An explanation report with a `quality` mapping.
            field: Key of the score inside `quality`; a quality record
                written before version 2 holds it under its old key (see
                `SCORES`).

        Returns:
            The score as a float, or None if the report, its `quality` entry or
            the score is not of the expected form, or the score is not a number
            in [0, 1].
        """
        if not isinstance(report, Mapping):
            return None
        quality = report.get("quality")
        if not isinstance(quality, Mapping):
            return None
        value = quality.get(field, quality.get(SCORES.get(field, "")))
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            return None
        return score

    def explain(self, explanations: evaluation.Explanations) -> list[Finding]:
        """Applies the required explanation quality thresholds.

        Args:
            explanations: The policy's explanation declaration.

        Returns:
            One finding per required method and required quality measure.

        Raises:
            ValueError: If a required quality measure has no threshold.
        """
        requirements = (
            (
                "stability",
                explanations.require_stability,
                explanations.stability_threshold,
                "stability",
            ),
            (
                "fidelity",
                explanations.require_fidelity,
                explanations.fidelity_threshold,
                "fidelity",
            ),
        )
        findings: list[Finding] = []
        for method in explanations.methods:
            report = self.reports.get(method)
            for field, required, threshold, label in requirements:
                if not required:
                    continue
                name = f"{method}.{label}"
                if threshold is None:
                    raise errors.InputError(
                        f"explanation '{method}' has no {label} threshold"
                    )
                score = self.grade(report, field)
                if score is None:
                    findings.append(
                        Finding(
                            kind=Kind.EXPLANATION,
                            name=name,
                            passed=False,
                            blocking=True,
                            reason=(
                                f"explanation '{method}' has no valid "
                                f"{label} score"
                            ),
                            expected=threshold,
                        )
                    )
                    continue
                passed = score >= threshold
                result = "passed" if passed else "failed"
                findings.append(
                    Finding(
                        kind=Kind.EXPLANATION,
                        name=name,
                        passed=passed,
                        blocking=True,
                        reason=f"explanation '{method}' {label} {result}: "
                        f"{score:g} >= {threshold:g}",
                        observed=score,
                        expected=threshold,
                    )
                )
        return findings
