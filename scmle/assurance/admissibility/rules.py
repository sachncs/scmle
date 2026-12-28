"""The admissibility rule by estimand type.

Per field the decision is `admit`, `quarantine` (excluded, reversible, reason
logged) or `admit_flagged`.

* `predictive`: a field is admissible iff its value is known before the
  prediction moment, at least the declared lag (`Rule.lag`) before it, and it is
  available at serving. Mediators, colliders and post-treatment variables
  known by then are NOT excluded: causal roles do not govern a pure
  prediction task, so this rule never reads a graph.
* `causal`: the timing rule above, and additionally the field must be an
  admissible covariate for the declared DAG: not a descendant of the
  treatment, and adding it to the smallest valid back-door set keeps the set
  valid (a collider whose conditioning opens a path fails this). The graph is
  a hypothesis, so a causal admission is only as good as the graph.

A field whose timing or serving availability is unknown is `unverified`: in
strict mode it is quarantined, in permissive mode admitted with a flag. A
log that disagrees with the stored values quarantines the field in both
modes. A leakage suspicion alone quarantines a field only when the leakage
detector has a current certificate and the field is unverified (its as-of
rule is unverified or its serving availability is unknown); otherwise a
suspect is admitted, flagged when its as-of rule is only attested.
"""

from collections.abc import Mapping
import dataclasses
import datetime
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.admissibility import dag
from scmle.assurance.admissibility import provenance
from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

# The one stored version of the admissibility report.
FORMAT_VERSION = 3
KINDS = ("predictive", "causal")


class Mode(enum.StrEnum):
    """What to do with fields whose provenance is unverified."""

    STRICT = "strict"
    PERMISSIVE = "permissive"


class Admission(enum.StrEnum):
    """What happens to a field."""

    ADMIT = "admit"
    QUARANTINE = "quarantine"
    ADMIT_FLAGGED = "admit_flagged"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """The decision for one field and why.

    Attributes:
        name: Field name.
        admission: The decision.
        tier: Evidence tier of the field's as-of rule.
        reasons: Plain-language reasons, in the order they applied.
        suspected: A leakage suspicion remains on record.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    name: str
    admission: Admission
    tier: qualification.Tier
    reasons: tuple[str, ...]
    suspected: bool = False

    def encode(self) -> dict[str, Any]:
        """Converts the decision to a JSON-ready record.

        Returns:
            A dict of the fields; enums as strings, reasons as a list.
        """
        return {
            "name": self.name,
            "admission": self.admission.value,
            "tier": self.tier.value,
            "reasons": list(self.reasons),
            "suspected": self.suspected,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a decision, rejecting unknown or missing fields.

        Args:
            record: A mapping in the form `encode` returns.

        Returns:
            The decision. Unexpected or missing fields and unknown enum
            values are rejected with a `ValueError`.
        """
        layout = qualification.Stored(kind=cls).require(record)
        return cls(
            name=layout["name"],
            admission=Admission(layout["admission"]),
            tier=qualification.Tier(layout["tier"]),
            reasons=tuple(layout["reasons"]),
            suspected=layout["suspected"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rule:
    """The timing rule and, for a causal estimand, the graph rule.

    Attributes:
        mode: What to do with fields whose provenance is unverified.
        lag: Delay the charter declares between the as-of time and the
            prediction moment, in seconds, at least 0; a value known exactly
            this long before the moment is admissible.
        today: Day on which attestations must be valid, or None to skip the
            expiry test.
    """

    mode: Mode = Mode.STRICT
    lag: float = 0.0
    today: datetime.date | None = None

    def __post_init__(self) -> None:
        """Validates the declared lag.

        Raises:
            ValueError: If `lag` is negative or not finite.
        """
        lag = qualification.Field(name="declared_lag_seconds").finite(self.lag)
        if lag < 0.0:
            logger.debug("admissibility refused: negative declared lag")
            raise errors.InputError("declared_lag_seconds must be non-negative")

    def diagnose(self, record: provenance.Pedigree) -> str | None:
        """Finds the reason a field fails the timing rule outright, if any.

        Args:
            record: The field's provenance.

        Returns:
            The reason of the first failed check, in the order: the change log
            disagrees with the stored values, the field is unavailable at
            serving, the lead is below the declared lag; None when none failed.
        """
        check = record.reconstruction
        if check is not None and not check.passed:
            return (
                f"change log disagrees with {check.mismatched} of {check.rows} "
                "stored values"
            )
        if record.availability is provenance.Availability.NO:
            return "not available at serving"
        lead = record.lead.seconds
        if lead is not None and lead < self.lag:
            return (
                f"known {lead:g} s before the moment, less than the declared "
                f"{self.lag:g} s"
            )
        return None

    def forecastable(
        self,
        record: provenance.Pedigree,
        suspect: bool = False,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
    ) -> Decision:
        """Decides the admissibility of one field for a predictive estimand.

        The timing rule alone: causal roles (mediator, collider,
        post-treatment) are not consulted.

        Args:
            record: The field's provenance.
            suspect: Whether the leakage tests called the field a suspect.
            gate: Whether the leakage detector may gate.

        Returns:
            The decision, with the reasons that applied. A failed log check,
            unavailability at serving, or a lead below the declared lag
            quarantines the field. An unknown serving availability or an
            unverified tier quarantines in strict mode and admits flagged
            otherwise; for a leakage suspect it becomes quarantine when
            `gate` is gating. Otherwise a suspect with a confirmed tier
            is admitted and one with an attested tier is admitted flagged.
        """
        tier = record.tier(self.today)
        failure = self.diagnose(record)
        if failure is not None:
            return Decision(
                name=record.name,
                admission=Admission.QUARANTINE,
                tier=tier,
                reasons=(failure,),
                suspected=suspect,
            )
        reasons: list[str] = []
        unknown_serving = record.availability is provenance.Availability.UNKNOWN
        if unknown_serving:
            reasons.append("availability at serving is unknown")
        if tier is qualification.Tier.UNVERIFIED:
            reasons.append("as-of rule is unverified")
        if unknown_serving or tier is qualification.Tier.UNVERIFIED:
            admission = (
                Admission.QUARANTINE
                if self.mode is Mode.STRICT
                else Admission.ADMIT_FLAGGED
            )
            if suspect:
                reasons.append("leakage suspicion with no as-of evidence")
                if gate is certificates.Authority.GATING:
                    admission = Admission.QUARANTINE
            return Decision(
                name=record.name,
                admission=admission,
                tier=tier,
                reasons=tuple(reasons),
                suspected=suspect,
            )
        admission = Admission.ADMIT
        if suspect:
            if tier is qualification.Tier.CONFIRMED:
                reasons.append(
                    "leakage suspicion kept: log-derived as-of precedes the "
                    "moment"
                )
            else:
                admission = Admission.ADMIT_FLAGGED
                reasons.append(
                    "leakage suspicion; as-of is attested, not logged"
                )
        else:
            reasons.append("known before the moment and available at serving")
        return Decision(
            name=record.name,
            admission=admission,
            tier=tier,
            reasons=tuple(reasons),
            suspected=suspect,
        )

    def trace(
        self,
        timing: Decision,
        name: str,
        graph: dag.Dag,
        treatment: str,
        outcome: str,
    ) -> Decision:
        """Applies the graph rule to a field that passed the timing rule.

        Args:
            timing: The timing decision, whose reasons are kept and extended.
            name: The field's name; neither the treatment nor the outcome.
            graph: The DAG hypothesis.
            treatment: Treatment node.
            outcome: Outcome node.

        Returns:
            The timing decision with the graph rule's reason added, and the
            admission changed where the rule quarantines or flags the field.
        """
        if name not in graph.nodes:
            return dataclasses.replace(
                timing,
                admission=(
                    Admission.QUARANTINE
                    if self.mode is Mode.STRICT
                    else Admission.ADMIT_FLAGGED
                ),
                reasons=(*timing.reasons, "field is not in the declared DAG"),
            )
        if name in graph.descendants(treatment):
            return dataclasses.replace(
                timing,
                admission=Admission.QUARANTINE,
                reasons=(*timing.reasons, "descendant of the treatment"),
            )
        base = graph.deconfound(treatment, outcome)
        if base is None:
            return dataclasses.replace(
                timing,
                admission=Admission.ADMIT_FLAGGED,
                reasons=(
                    *timing.reasons,
                    "no valid adjustment set from observed variables",
                ),
            )
        if graph.adjusts(treatment, outcome, {*base, name}):
            return dataclasses.replace(
                timing,
                reasons=(*timing.reasons, "keeps the back-door set valid"),
            )
        return dataclasses.replace(
            timing,
            admission=Admission.QUARANTINE,
            reasons=(
                *timing.reasons,
                "adjusting for it opens a back-door path (collider)",
            ),
        )

    def adjudicate(
        self,
        record: provenance.Pedigree,
        graph: dag.Dag,
        treatment: str,
        outcome: str,
        suspect: bool = False,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
    ) -> Decision:
        """Decides the admissibility of one field as a covariate.

        Applies the predictive timing rule first, then the graph rule. A field
        the timing rule quarantines keeps that decision. Otherwise a field that
        is not in the graph is quarantined in strict mode and admitted with a
        flag in permissive mode, a descendant of the treatment is quarantined, a
        field is admitted with a flag when no observed adjustment set is valid,
        and a field whose addition to the smallest valid adjustment set breaks
        the back-door criterion (a collider) is quarantined.

        Args:
            record: The field's provenance.
            graph: The DAG hypothesis.
            treatment: Treatment node.
            outcome: Outcome node.
            suspect: Whether the leakage tests called the field a suspect.
            gate: Whether the leakage detector may gate.

        Returns:
            The decision. The treatment and outcome themselves are not
            covariates and are decided on timing alone.

        Raises:
            ValueError: When the graph rule is reached, if the treatment or
                outcome is not a node of `graph`, the same node is given as
                both, or `Dag.deconfound` refuses the adjustment-set search as
                too large.
        """
        timing = self.forecastable(record, suspect, gate)
        if timing.admission is Admission.QUARANTINE:
            return timing
        name = record.name
        if name in (treatment, outcome):
            return dataclasses.replace(
                timing, reasons=(*timing.reasons, "treatment or outcome node")
            )
        return self.trace(timing, name, graph, treatment, outcome)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Admissibility:
    """The table written as `admissibility_table.json`.

    Attributes:
        kind: Estimand kind, `predictive` or `causal`.
        mode: Strict or permissive.
        decisions: One per field, in the order of the provenance table.
        dag_hash: Hash of the graph used, or None; written as
            `digests.dag`.
        adjustment: The back-door set found, for a causal estimand;
            written as `adjustment`.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 3

    kind: str
    mode: Mode
    decisions: tuple[Decision, ...]
    dag_hash: str | None
    adjustment: tuple[str, ...] | None

    def __post_init__(self) -> None:
        """Validates the table.

        Raises:
            ValueError: If `kind` is not `predictive` or `causal`, or field
                names repeat.
        """
        if self.kind not in KINDS:
            logger.debug("admissibility refused: unknown kind")
            raise errors.InputError(f"kind must be one of {KINDS}")
        names = [d.name for d in self.decisions]
        if len(set(names)) != len(names):
            raise errors.InputError("field names must be unique")

    def names(self, admission: Admission) -> tuple[str, ...]:
        """Lists the fields that received an admission.

        Args:
            admission: The admission to select.

        Returns:
            Field names with that admission, in decision order.
        """
        return tuple(d.name for d in self.decisions if d.admission is admission)

    def encode(self) -> dict[str, Any]:
        """Converts the table to a JSON-ready document.

        Returns:
            A dict with the format version, kind, mode, DAG hash,
            adjustment set (as a list, or None) and the decisions.
        """
        return {
            "format_version": FORMAT_VERSION,
            "kind": self.kind,
            "mode": self.mode.value,
            "adjustment": None
            if self.adjustment is None
            else list(self.adjustment),
            "decisions": [d.encode() for d in self.decisions],
            "digests": {"dag": self.dag_hash},
        }

    @classmethod
    def build(
        cls,
        table: provenance.Dictionary,
        kind: str,
        rule: Rule,
        suspects: Mapping[str, bool] | None = None,
        gates: Mapping[str, certificates.Authority] | None = None,
        graph: dag.Dag | None = None,
        treatment: str | None = None,
        outcome: str | None = None,
    ) -> Self:
        """Decides every field of a provenance table.

        Args:
            table: Provenance of every field.
            kind: `predictive` or `causal`.
            rule: The mode, declared lag and day of the timing rule.
            suspects: Leakage suspicion per field name; absent means no.
            gates: Whether the leakage detector may gate, per field (absent
                means descriptive).
            graph: DAG hypothesis; required for `causal`, ignored for
                `predictive`.
            treatment: Treatment node; required for `causal`.
            outcome: Outcome node; required for `causal`.

        Returns:
            The table, with one decision per field in table order.

        Raises:
            ValueError: If `kind` is unknown, or a causal estimand lacks a
                graph, treatment or outcome.
        """
        if kind not in KINDS:
            logger.debug("admissibility refused: unknown kind")
            raise errors.InputError(f"kind must be one of {KINDS}")
        flags = suspects or {}
        told = gates or {}
        descriptive = certificates.Authority.DESCRIPTIVE
        if kind == "predictive":
            decisions = tuple(
                rule.forecastable(
                    f, flags.get(f.name, False), told.get(f.name, descriptive)
                )
                for f in table.fields
            )
            return cls(
                kind=kind,
                mode=rule.mode,
                decisions=decisions,
                dag_hash=None,
                adjustment=None,
            )
        if graph is None or treatment is None or outcome is None:
            logger.debug("admissibility refused: causal estimand without graph")
            raise errors.InputError(
                "a causal estimand needs a graph, treatment, outcome"
            )
        decisions = tuple(
            rule.adjudicate(
                f,
                graph,
                treatment,
                outcome,
                flags.get(f.name, False),
                told.get(f.name, descriptive),
            )
            for f in table.fields
        )
        return cls(
            kind=kind,
            mode=rule.mode,
            decisions=decisions,
            dag_hash=graph.digest(),
            adjustment=graph.deconfound(treatment, outcome),
        )
