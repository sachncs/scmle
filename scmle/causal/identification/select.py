"""Choosing an identification strategy from the charter alone.

A strategy is eligible only if the charter's estimand matches it, every
assumption it needs is attested and the data design it needs is declared.
The function reads the causal block and (optionally) a declared DAG; it never
sees outcome values and imports no estimator, so choosing is not a
specification search. When nothing is eligible the result is a refusal:
`status="not_identified"`, the missing pieces per strategy, and no estimate.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.contracts import records

logger = logging.getLogger(__name__)

IDENTIFIED = "identified"
NOT_IDENTIFIED = "not_identified"
ASSOCIATIONAL = (
    "any summary printed next to this report is associational, not causal"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """Why a strategy is or is not eligible.

    Attributes:
        strategy: Registry name.
        eligible: Whether every requirement holds.
        assumptions: Required assumptions not attested.
        design: Required design fields not declared.
        reasons: Other reasons (estimand mismatch, DAG failure, ...).
        checked: For back-door adjustment, whether a DAG verified the
            adjustment set; False caps the tier at `attested`.
    """

    strategy: str
    eligible: bool
    assumptions: tuple[str, ...] = ()
    design: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    checked: bool = False

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {},
        groups={
            "missing": {
                "missing_assumptions": "assumptions",
                "missing_design": "design",
            },
        },
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the strategy, eligibility, the missing pieces, the
            reasons and whether a DAG checked the adjustment set.
        """
        return self.spelling.write(
            {
                "strategy": self.strategy,
                "eligible": self.eligible,
                "missing_assumptions": list(self.assumptions),
                "missing_design": list(self.design),
                "reasons": list(self.reasons),
                "adjustment_checked_by_dag": self.checked,
            }
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """The selector's output (`identification_plan.json`).

    Attributes:
        status: `identified` or `not_identified`.
        primary: The first eligible strategy in priority order, or None.
        multiverse: Other eligible strategies, in order.
        verdicts: One verdict per considered strategy.
        order: The priority order that was used.
        chartered: Whether the order came from the charter.
    """

    status: str
    primary: str | None
    multiverse: tuple[str, ...]
    verdicts: tuple[Verdict, ...]
    order: tuple[str, ...]
    chartered: bool

    def verdict(self, name: str) -> Verdict:
        """Looks up the verdict of one strategy.

        Args:
            name: Registry name of the strategy.

        Returns:
            The verdict for that strategy.

        Raises:
            KeyError: If the strategy was not considered.
        """
        for item in self.verdicts:
            if item.strategy == name:
                return item
        raise KeyError(name)

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"order_chartered": "chartered"}
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready plan.

        Returns:
            A mapping of the status, primary strategy, multiverse, order,
            whether the order is chartered (`chartered`) and per-strategy
            verdicts. A plan that is not identified adds a null
            estimate, the action `refuse_claim` and a note that any printed
            summary is associational.
        """
        record: dict[str, Any] = {
            "status": self.status,
            "primary": self.primary,
            "multiverse": list(self.multiverse),
            "order": list(self.order),
            "order_chartered": self.chartered,
            "strategies": [v.encode() for v in self.verdicts],
        }
        if self.status == NOT_IDENTIFIED:
            record["estimate"] = None
            record["action"] = "refuse_claim"
            record["note"] = ASSOCIATIONAL
        return self.spelling.write(record)

    @classmethod
    def select(
        cls,
        spec: causal.Question,
        dag: scmle.assurance.admissibility.dag.Dag | None = None,
    ) -> "Plan":
        """Chooses the primary strategy and the declared multiverse.

        Args:
            spec: The charter's causal block.
            dag: The declared DAG hypothesis, if the charter declares one.

        Returns:
            The plan; `status` is `not_identified` when nothing is eligible.
        """
        chartered = bool(spec.strategies)
        order = spec.strategies if chartered else tuple(STRATEGIES)
        verdicts = []
        for name in order:
            strategy = STRATEGIES.get(name)
            if strategy is None:
                verdicts.append(
                    Verdict(
                        strategy=name,
                        eligible=False,
                        reasons=(f"unknown strategy {name}",),
                    )
                )
            else:
                verdicts.append(strategy.judge(spec, dag))
        eligible = tuple(v.strategy for v in verdicts if v.eligible)
        logger.info(
            "selector: %d of %d strategies eligible", len(eligible), len(order)
        )
        return cls(
            status=IDENTIFIED if eligible else NOT_IDENTIFIED,
            primary=eligible[0] if eligible else None,
            multiverse=eligible[1:],
            verdicts=tuple(verdicts),
            order=tuple(order),
            chartered=chartered,
        )

    def refusal(self, spec: causal.Question) -> Mapping[str, Any]:
        """Builds the `identification_report.json` of an unidentified run.

        Args:
            spec: The charter's causal block.

        Returns:
            A mapping with status `not_identified`, the estimand, treatment
            and outcome, a null estimate, the action `refuse_claim`, what
            each strategy is missing and a note that any printed summary is
            associational.
        """
        missing = {
            v.strategy: Verdict.spelling.write(
                {
                    "missing_assumptions": list(v.assumptions),
                    "missing_design": list(v.design),
                    "reasons": list(v.reasons),
                }
            )
            for v in self.verdicts
        }
        return {
            "status": NOT_IDENTIFIED,
            "estimand": spec.estimand,
            "treatment": spec.treatment,
            "outcome": spec.outcome,
            "estimate": None,
            "action": "refuse_claim",
            "missing_per_strategy": missing,
            "note": ASSOCIATIONAL,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Method:
    """What a strategy needs before it may run.

    Attributes:
        name: Registry name.
        estimands: Charter estimands it can answer.
        assumptions: Required attested assumptions (the word
            `unconfoundedness_given` stands for the prefixed form).
        design: Causal-block fields that must be declared.
        family: Short description of the family.
    """

    name: str
    estimands: tuple[str, ...]
    assumptions: tuple[str, ...]
    design: tuple[str, ...]
    family: str

    def judge(
        self,
        spec: causal.Question,
        dag: scmle.assurance.admissibility.dag.Dag | None,
    ) -> Verdict:
        """Decides whether this strategy may run on this charter.

        Args:
            spec: The charter's causal block.
            dag: The declared DAG, or None.

        Returns:
            The verdict: eligible only when the estimand matches, every
            needed assumption is attested, every needed design field is
            declared and `admits` finds no failure. `admits` runs only when
            nothing else is missing.
        """
        reasons: list[str] = []
        if spec.estimand not in self.estimands:
            reasons.append(
                f"estimand {spec.estimand} is not answered by {self.name} "
                f"(answers {', '.join(self.estimands)})"
            )
        attested = set(spec.assumptions)
        missing = []
        for word in self.assumptions:
            if word == "unconfoundedness_given":
                if spec.adjusters is None:
                    missing.append(causal.UNCONFOUNDEDNESS_PREFIX + "<columns>")
            elif word not in attested:
                missing.append(word)
        absent = tuple(n for n in self.design if getattr(spec, n) is None)
        checked = False
        if not missing and not reasons:
            reasons, checked = self.admits(spec, dag)
        logger.debug(
            "selector: %s misses %d assumptions and %d design fields",
            self.name,
            len(missing),
            len(absent),
        )
        return Verdict(
            strategy=self.name,
            eligible=not (missing or absent or reasons),
            assumptions=tuple(missing),
            design=absent,
            reasons=tuple(reasons),
            checked=checked,
        )

    def admits(
        self,
        spec: causal.Question,  # noqa: ARG002 -- base-class hook; Backdoor reads it
        dag: scmle.assurance.admissibility.dag.Dag | None,  # noqa: ARG002 -- base-class hook; Backdoor reads it
    ) -> tuple[list[str], bool]:
        """Checks what the strategy needs beyond its assumptions and design.

        Args:
            spec: The charter's causal block.
            dag: The declared DAG, or None.

        Returns:
            The reasons it fails (none in the base class) and whether a DAG
            verified an adjustment set (False in the base class).
        """
        return ([], False)

    def prerequisites(self, spec: causal.Question) -> tuple[str, ...]:
        """Lists the attested assumptions this strategy relies on.

        Args:
            spec: The charter's causal block.

        Returns:
            The required assumptions, with the unconfoundedness requirement
            replaced by the charter's matching assumption words.
        """
        out: list[str] = []
        for word in self.assumptions:
            if word == "unconfoundedness_given":
                out.extend(
                    item
                    for item in spec.assumptions
                    if item.startswith(causal.UNCONFOUNDEDNESS_PREFIX)
                )
            else:
                out.append(word)
        return tuple(out)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Backdoor(Method):
    """Back-door adjustment, whose adjustment set a declared DAG must accept."""

    def admits(
        self,
        spec: causal.Question,
        dag: scmle.assurance.admissibility.dag.Dag | None,
    ) -> tuple[list[str], bool]:
        """Verifies the declared adjustment set against a declared DAG.

        Args:
            spec: The charter's causal block.
            dag: The declared DAG, or None.

        Returns:
            The reasons the set fails (empty when none) and whether a DAG
            verified it. Without a DAG the set is unchecked: no reason is
            given unless the charter declares a DAG that was not supplied.
        """
        names = spec.adjusters or ()
        if dag is None:
            if spec.dag:
                return (["a DAG is declared but was not supplied"], False)
            return ([], False)
        try:
            valid = dag.adjusts(spec.treatment, spec.outcome, names)
        except ValueError as error:
            # handled: returned as reason message
            return ([f"the declared DAG cannot check the set: {error}"], False)
        if not valid:
            return (
                [
                    (
                        "the declared adjustment set is not a valid back-door "
                        "set for the declared DAG"
                    )
                ],
                False,
            )
        return ([], True)


STRATEGIES: dict[str, Method] = {
    s.name: s
    for s in (
        Method(
            name="randomized_diff",
            estimands=("ATE",),
            assumptions=("randomized_assignment", "no_interference"),
            design=(),
            family="difference in means with a recorded assignment mechanism",
        ),
        Backdoor(
            name="backdoor_aipw",
            estimands=("ATE", "ATT"),
            assumptions=(
                "unconfoundedness_given",
                "positivity",
                "no_interference",
            ),
            design=(),
            family="cross-fitted augmented IPW under back-door adjustment",
        ),
        Method(
            name="did",
            estimands=("ATT_DID",),
            assumptions=(
                "parallel_trends",
                "no_anticipation",
                "no_interference",
            ),
            design=("unit", "time", "adoption"),
            family="group-time difference in differences",
        ),
        Method(
            name="iv",
            estimands=("LATE",),
            assumptions=(
                "instrument_relevance",
                "exclusion",
                "independence",
                "monotonicity",
            ),
            design=("instrument",),
            family="just-identified two-stage least squares",
        ),
        Method(
            name="rd",
            estimands=("LATE_RD",),
            assumptions=("continuity_at_cutoff", "no_manipulation"),
            design=("running_variable", "cutoff"),
            family="local linear regression discontinuity",
        ),
        Method(
            name="synth",
            estimands=("ATT_SC",),
            assumptions=("synthetic_hull", "no_interference"),
            design=("unit", "time"),
            family="synthetic control with placebo-in-space inference",
        ),
    )
}
