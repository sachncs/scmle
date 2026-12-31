"""Independent release gates that block a verdict on missing evidence."""

import abc
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

from scmle.contracts import errors
from scmle.contracts import evidence
from scmle.evaluation.release.finding import Finding
from scmle.evaluation.release.finding import Kind
from scmle.evaluation.release.verdict import Verdict

logger = logging.getLogger(__name__)


class Guard(abc.ABC):
    """An independent release gate that blocks a verdict it cannot clear.

    A model may satisfy its statistical success criteria while still being
    unsafe to release, so each guard is checked after the policy's own gates
    and fails closed on malformed or incomplete evidence.
    """

    __slots__ = ()

    def check(self, outcome: Verdict) -> Verdict:
        """Applies this guard to a verdict.

        Args:
            outcome: The evaluation to extend.

        Returns:
            `outcome` unchanged when the guard passes; otherwise a blocked
            evaluation with the guard's failed blocking finding added.

        Raises:
            TypeError: If `outcome` is not a `Verdict`.
        """
        if not isinstance(outcome, Verdict):
            logger.debug("refused release guard: outcome is not a Verdict")
            raise errors.KindError("outcome must be Verdict")
        if self.passes():
            return outcome
        finding = self.finding()
        logger.info(
            "release guard %s blocked the verdict for task %s",
            finding.name,
            outcome.task,
        )
        return outcome.block(finding)

    @abc.abstractmethod
    def passes(self) -> bool:
        """Returns whether the guarded evidence is complete and verified."""

    @abc.abstractmethod
    def finding(self) -> Finding:
        """Returns the failed blocking finding this guard adds."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Faults(Guard):
    """Blocks release until the persisted fault plan has verified evidence.

    Only an explicitly completed plan with ``execution_status=passed`` and
    ``release_blocked=false`` passes.

    Attributes:
        plan: The persisted fault-injection plan, as a mapping.
    """

    plan: Any

    def passes(self) -> bool:
        """Returns whether the plan ran, passed and does not block release.

        Returns:
            True only for a mapping plan that passed and is not blocked.
        """
        return (
            isinstance(self.plan, Mapping)
            and self.plan.get("execution_status") == "passed"
            and self.plan.get("release_blocked") is False
        )

    def finding(self) -> Finding:
        """Returns the failed reliability finding for an incomplete plan.

        Returns:
            The blocking finding, observing the plan's execution status.
        """
        return Finding(
            kind=Kind.RELIABILITY,
            name="fault_injection",
            passed=False,
            blocking=True,
            reason=(
                "fault-injection recovery evidence is not complete; "
                "release blocked"
            ),
            observed=(
                str(self.plan.get("execution_status"))
                if isinstance(self.plan, Mapping)
                else "missing"
            ),
            expected="execution_status=passed and release_blocked=false",
            evidence=("fault_injection_plan.json",),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attestation(Guard):
    """Blocks release until packaged evidence has a valid signed attestation.

    Attributes:
        record: The attestation, as a mapping holding a `signature` with an
            `hmac-sha256` algorithm and a non-blank value.
        verified: Whether the signature was checked and is valid. A
            signature that was not checked does not pass (ERR-4).
    """

    record: Any
    verified: bool

    def signature(self) -> Any:
        """Returns the attestation's signature entry.

        Returns:
            The `signature` value of a mapping record, otherwise None.
        """
        if isinstance(self.record, Mapping):
            return self.record.get("signature")
        return None

    def passes(self) -> bool:
        """Returns whether the signature is present, well formed and verified.

        Returns:
            True only for a verified non-blank hmac-sha256 signature.
        """
        signature = self.signature()
        return (
            isinstance(signature, Mapping)
            and signature.get("algorithm") == "hmac-sha256"
            and isinstance(signature.get("value"), str)
            and bool(signature["value"].strip())
            and self.verified is True
        )

    def finding(self) -> Finding:
        """Returns the failed security finding for a missing attestation.

        Returns:
            The blocking finding, observing whether the attestation is
            unsigned, signed but unchecked, or invalid.
        """
        signature = self.signature()
        return Finding(
            kind=Kind.SECURITY,
            name="release_attestation",
            passed=False,
            blocking=True,
            reason="release attestation is missing or invalid; release blocked",
            observed=(
                "invalid"
                if signature and self.verified is False
                else "signed"
                if signature
                else "unsigned"
            ),
            expected="verified hmac-sha256 attestation signature",
            evidence=("release_attestation.json",),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Countersignature(Guard):
    """Blocks release until the persisted evidence index is signed.

    Attributes:
        index: The persisted evidence index, or None if missing.
        verified: Whether the index signature was verified.
    """

    index: evidence.Index | None
    verified: bool

    def signed(self) -> bool:
        """Returns whether the index exists and carries a signature.

        Returns:
            True for an evidence index with a signature.
        """
        return (
            isinstance(self.index, evidence.Index)
            and self.index.signature is not None
        )

    def passes(self) -> bool:
        """Returns whether the index is signed and its signature verified.

        Returns:
            True only for a signed, verified index.
        """
        return self.signed() and bool(self.verified)

    def finding(self) -> Finding:
        """Returns the failed security finding for an unsigned index.

        Returns:
            The blocking finding, observing whether the index is unsigned or
            its signature invalid.
        """
        return Finding(
            kind=Kind.SECURITY,
            name="release_evidence",
            passed=False,
            blocking=True,
            reason=(
                "release evidence index is missing or has an invalid "
                "signature; release blocked"
            ),
            observed=(
                "invalid" if self.signed() and not self.verified else "unsigned"
            ),
            expected="verified hmac-sha256 evidence index signature",
            evidence=("release_evidence.json",),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Holistic(Guard):
    """Blocks release when the default gate set has nothing to rule on.

    The default release gates (plan/research/ml_testing.md section 3.2)
    decide release whenever success criteria are declared, so a run whose
    evaluation record holds no holistic assessment fails closed.

    Attributes:
        assessed: Whether the evaluation record holds the holistic
            assessment the gates rule on.
    """

    assessed: bool

    def passes(self) -> bool:
        """Returns whether the holistic assessment is present.

        Returns:
            `assessed`.
        """
        return self.assessed is True

    def finding(self) -> Finding:
        """Returns the failed input finding for a missing assessment.

        Returns:
            The blocking finding.
        """
        return Finding(
            kind=Kind.INPUT,
            name="assessment",
            passed=False,
            blocking=True,
            reason=(
                "the holistic assessment is missing, so the default release "
                "gates cannot rule; release blocked"
            ),
            observed="missing",
            expected="holistic assessment in the evaluation record",
        )
