"""Selects, estimates, falsifies and tiers one chartered causal claim."""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

import numpy
import pandas

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
import scmle.assurance.ledger.budget
from scmle.causal.identification import battery
from scmle.causal.identification import select
from scmle.causal.identification import tier
import scmle.causal.identification.certified
from scmle.causal.identification.run.adjustment import Backdoor
from scmle.causal.identification.run.adjustment import Experiment
from scmle.causal.identification.run.documents import Outcome
from scmle.causal.identification.run.estimator import Est
from scmle.causal.identification.run.estimator import Estimator
from scmle.causal.identification.run.exogeneity import Discontinuity
from scmle.causal.identification.run.exogeneity import Instrument
from scmle.causal.identification.run.panel import Differences
from scmle.causal.identification.run.panel import Synth
from scmle.causal.identification.run.strata import Strata
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

INTERVAL_GATES = {
    "backdoor_aipw": "coverage_aipw",
    "randomized_diff": "coverage_randomized",
    "did": "coverage_did",
    "iv": "coverage_iv",
    "rd": "coverage_rd",
    "synth": "size_synth",
}


DESIGN_GATES = {
    "backdoor_aipw": ("overlap",),
    "iv": ("iv_strength",),
    "rd": ("density_rd",),
}


BATTERY_GATES = {
    "backdoor_aipw": "battery_nco",
    "randomized_diff": "battery_nco",
    "did": "battery_pretrend",
    "iv": "battery_iv",
    "rd": "battery_rd",
    "synth": "battery_synth",
}


SENSITIVITY_GATES = {
    "backdoor_aipw": "sensitivity_bound",
    "did": "sensitivity_did",
}


ADAPTERS: dict[str, type[Estimator]] = {
    "backdoor_aipw": Backdoor,
    "randomized_diff": Experiment,
    "did": Differences,
    "iv": Instrument,
    "rd": Discontinuity,
    "synth": Synth,
}


NOT_ESTIMATED = (
    "no estimate was computed on the confirmation set: it was not available "
    "to the run, or the claim could not be registered, so the claim is "
    "unverified. `identify` computes the estimate on the single opening of C "
    "when the ledger hands it the released rows (`scmle.causal.claim`)."
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """The primary estimate of the chosen strategy and the levels it used.

    Attributes:
        plan: The selector's plan.
        spec: The charter's causal block.
        strategy: Registry name of the chosen strategy.
        adapter: The strategy's estimator, prepared on `X`.
        primary: The primary estimate on `C`.
        level: Confidence level of the primary interval.
        alpha: The primary level, `1 - level`.
        falsify: Familywise level of the falsification battery.
    """

    plan: select.Plan
    spec: causal.Question
    strategy: str
    adapter: Estimator
    primary: Est
    level: float
    alpha: float
    falsify: float

    def fragility(self, c: pandas.DataFrame) -> dict[str, Any]:
        """Assesses sensitivity to unmeasured confounding, if it can be done.

        Args:
            c: The confirmation rows.

        Returns:
            The sensitivity document of the strategy, or a note that a single
            treated unit has only the placebo permutation.
        """
        if self.adapter.unit:
            return {
                "holds": None,
                "note": (
                    "single treated unit: inference is the placebo permutation"
                ),
            }
        return self.adapter.sensitivity(c, self.level)

    def caveats(self, *, checked: bool) -> list[str]:
        """Lists the notes about what the run could not do or check.

        Args:
            checked: Whether a declared DAG verified the adjustment set.

        Returns:
            A note for each negative-control exposure that the strategy does
            not support, then a note when the adjustment set is unchecked.
        """
        notes = [
            f"negative-control exposure {control.variable} is only "
            "supported for backdoor_aipw and was not run"
            for control in self.spec.controls
            if control.kind == "exposure" and self.strategy != "backdoor_aipw"
        ]
        if not checked:
            notes.append(
                "the adjustment set is an unchecked attestation (no DAG): the "
                "tier cannot exceed attested"
            )
        return notes

    def refute(
        self, c: pandas.DataFrame
    ) -> tuple[battery.Battery, Mapping[str, Any], list[str]]:
        """Runs the falsification battery and the replication on `C`.

        Args:
            c: The confirmation rows.

        Returns:
            The battery report, the replication result (no columns and
            `passed` None when no strata are declared or there is a single
            treated unit) and the notes: one when the controls raised
            `ValueError`, in which case the battery ran on no tests.
        """
        adapter = self.adapter
        tests: list[battery.Test] = []
        notes: list[str] = []
        try:
            tests = adapter.controls(c, self.level)
        except ValueError as error:
            # handled: returned as a refusal or note with the error text
            logger.warning("negative controls could not run")
            notes.append(f"controls could not run: {error}")
        found = battery.Battery.correct(tests, self.falsify)
        replicated: dict[str, Any]
        if self.spec.strata and not adapter.unit:
            replicated = Strata(
                adapter=adapter, rows=c, level=self.level
            ).replicate(self.primary.estimate, self.falsify)
        else:
            replicated = {"by_column": {}, "passed": None}
        return found, replicated, notes

    def grade(
        self,
        found: battery.Battery,
        replicated: Mapping[str, Any],
        sens: Mapping[str, Any],
        attestors: Mapping[str, str] | None,
        certified: tuple[str, ...],
    ) -> tuple[tier.Assignment, tuple[str, ...], bool]:
        """Tiers the claim from what the run found.

        Args:
            found: The falsification battery.
            replicated: The replication result.
            sens: The sensitivity document.
            attestors: Assumption to the named attestor.
            certified: Gates with a current passing certificate.

        Returns:
            The tier decision, the assumptions the strategy relies on, and
            whether the adjustment set is checked (always for a strategy
            other than backdoor_aipw; by a declared DAG for backdoor_aipw).
        """
        strategy, adapter = self.strategy, self.adapter
        needed = select.STRATEGIES[strategy].prerequisites(self.spec)
        checked = (
            strategy != "backdoor_aipw" or self.plan.verdict(strategy).checked
        )
        facts = tier.Inputs(
            identified=True,
            needed=needed,
            attestors=dict(attestors or {}),
            confirmatory=not adapter.unit,
            sound=True,
            gates=DESIGN_GATES.get(strategy, ()),
            interval=INTERVAL_GATES[strategy],
            ran=found.ran,
            passed=found.passed,
            negative=bool(self.spec.controls),
            gate=BATTERY_GATES[strategy],
            replicated=replicated["passed"],
            holds=sens.get("holds"),
            sensitivity=SENSITIVITY_GATES.get(strategy),
            unit=adapter.unit,
            instrument=adapter.weak,
            certified=certified,
            checked=checked,
        )
        return tier.Assignment.decide(facts), needed, checked

    def chronicle(
        self,
        notes: list[str],
        checks: Mapping[str, Any] | None,
        subgroups: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Builds the identification report of an estimated claim.

        Args:
            notes: Remarks for the report.
            checks: What was found about the declared DAG, or None.
            subgroups: The labelled subgroup report, or None.

        Returns:
            The report: status, strategy, levels, the primary estimate, the
            design diagnostics, notes and the stated verdict, plus the DAG
            checks and subgroups when given.
        """
        primary = self.primary
        verdict = Outcome.arbitrate(self.spec)
        verdict["interval_excludes_zero"] = (
            primary.conclusive() if numpy.isfinite(primary.low) else None
        )
        report = {
            "status": select.IDENTIFIED,
            "strategy": self.strategy,
            "estimand": self.spec.estimand,
            "level": self.level,
            "alpha_primary": self.alpha,
            "alpha_falsify": self.falsify,
            "estimate": {
                "point": primary.estimate,
                "se": primary.se,
                "low": primary.low,
                "high": primary.high,
                "n": primary.n,
                "detail": dict(primary.detail),
            },
            "design": self.adapter.design,
            "multiverse_not_run": list(self.plan.multiverse),
            "notes": notes,
            "verdict": verdict,
        }
        if checks is not None:
            report["dag"] = dict(checks)
        if subgroups is not None:
            report["subgroups"] = subgroups
        return report

    def confirm(
        self,
        c: pandas.DataFrame,
        attestors: Mapping[str, str] | None,
        certified: tuple[str, ...],
        named: tuple[str, ...] | None,
        checks: Mapping[str, Any] | None,
        attestations: Mapping[str, Any] | None,
    ) -> Outcome:
        """Falsifies, assesses and tiers a claim whose primary estimate exists.

        Args:
            c: The confirmation rows.
            attestors: Assumption to the named attestor.
            certified: Gates with a current passing certificate.
            named: The certified gates the caller named, or None (see
                `Strata.certify`).
            checks: What was found about the declared DAG, or None.
            attestations: What was decided about the signed attestations,
                or None.

        Returns:
            The five documents, their hashes and the tier decision.
        """
        spec = self.spec
        found, replicated, notes = self.refute(c)
        sens = self.fragility(c)
        subgroups = Strata(
            adapter=self.adapter, rows=c, level=self.level
        ).report(spec, named)
        decision, needed, checked = self.grade(
            found, replicated, sens, attestors, certified
        )
        notes.extend(self.caveats(checked=checked))
        report = self.chronicle(notes, checks, subgroups)
        falsification = {
            **found.encode(),
            "replication": replicated,
            "gate": BATTERY_GATES[self.strategy],
        }
        return Outcome.assemble(
            self.plan,
            spec,
            report,
            falsification,
            sens,
            decision,
            self.strategy,
            needed,
            attestors,
            certified,
            subgroups,
            attestations,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Identification:
    """One chartered causal claim and the exploration rows it is designed on.

    Attributes:
        spec: The charter's causal block.
        x: Exploration rows (design, nuisances, bandwidth).
        budget: The charter's error budget; its confirmation level is split
            into the primary level and `alpha_falsify` (weights 4:1).
        dag: The declared DAG, if any.
        seed: Seed of the learners.
        learner: `linear` or `boosted` nuisance learners.
        checks: What the admissibility stage found about the declared DAG on
            `X` (its hash, the conditional-independence falsification, the
            adjustment members the graph rules refused); copied into the
            identification report.
    """

    spec: causal.Question
    x: pandas.DataFrame
    budget: scmle.assurance.ledger.budget.Alpha
    dag: scmle.assurance.admissibility.dag.Dag | None = None
    seed: int = 0
    learner: str = "linear"
    checks: Mapping[str, Any] | None = None

    def levels(self) -> tuple[float, float]:
        """Splits the confirmation level into the primary and falsify levels.

        Returns:
            ``(alpha_primary, alpha_falsify)``, the confirmation level divided
            in the ratio 4 to 1.
        """
        parts = self.budget.apportion(battery.FALSIFY_WEIGHTS)
        return (
            float(parts["estimate"].confirmation.alpha),
            float(parts["falsify"].confirmation.alpha),
        )

    def design(self, strategy: str, falsify: float) -> Estimator:
        """Builds the strategy's estimator and runs its design check on `X`.

        Args:
            strategy: Registry name of the chosen strategy.
            falsify: Familywise level of the falsification battery.

        Returns:
            The prepared estimator; its `refusal` says why the claim must be
            refused when the design check raised `ValueError` or refused it.
        """
        adapter = ADAPTERS[strategy](
            self.spec, self.x, self.seed, self.learner, falsify
        )
        try:
            adapter.prepare()
        except ValueError as error:
            # handled: returned as a refusal or note with the error text
            logger.info("design check of %s raised: claim refused", strategy)
            adapter.refusal = f"design could not be assessed: {error}"
        return adapter

    def identify(
        self,
        c: pandas.DataFrame,
        attestors: Mapping[str, str] | None = None,
        certified: tuple[str, ...] | None = None,
        attestations: Mapping[str, Any] | None = None,
    ) -> Outcome:
        """Selects, estimates, falsifies, assesses and tiers the claim.

        Args:
            c: Confirmation rows; used for the estimate, controls,
                replication, sensitivity and subgroups, never to fit
                nuisances or a bandwidth.
            attestors: Assumption to the named attestor.
            certified: Gates with a current passing certificate; None loads
                the shipped certificate file, and an empty tuple certifies
                nothing.
            attestations: What `attest.Applied.apply` decided about the
                signed attestations (`Applied.encode()`), copied into the
                claim file.

        Returns:
            The five documents, their hashes and the tier decision. A
            `ValueError` from the adapter's design check or primary estimate
            is not raised: it gives the refusal documents with the error
            text as the reason, as does a failed overlap or density gate. A
            `ValueError` from the controls is recorded as a note instead.
        """
        spec = self.spec
        plan = select.Plan.select(spec, self.dag)
        if plan.primary is None:
            return Outcome.refuse(plan, spec, checks=self.checks)
        named = certified
        if certified is None:
            certified = tuple(
                sorted(
                    scmle.causal.identification.certified.Certificates().passed()
                )
            )
        alpha, falsify = self.levels()
        level = 1.0 - alpha
        strategy = plan.primary
        adapter = self.design(strategy, falsify)
        if adapter.refusal:
            return Outcome.refuse(plan, spec, adapter.refusal, self.checks)
        try:
            primary = adapter.estimate(c, level)
        except ValueError as error:
            # handled: returned as a refusal or note with the error text
            logger.info(
                "primary estimate of %s raised: claim refused", strategy
            )
            return Outcome.refuse(plan, spec, str(error), self.checks)
        trial = Trial(
            plan=plan,
            spec=spec,
            strategy=strategy,
            adapter=adapter,
            primary=primary,
            level=level,
            alpha=alpha,
            falsify=falsify,
        )
        return trial.confirm(
            c, attestors, certified, named, self.checks, attestations
        )

    def diagnose(self) -> Outcome:
        """Selects and diagnoses the design on `X`, with no estimate.

        Used by the pipeline stage, which never hands `C` to this module: the
        plan, the refusal if there is one, the design diagnostics and a claim
        file at tier `unverified`.

        Returns:
            The five documents, their hashes and a tier decision at
            `unverified` (or the refusal documents when the claim is not
            identified).
        """
        spec = self.spec
        plan = select.Plan.select(spec, self.dag)
        if plan.primary is None:
            return Outcome.refuse(plan, spec, checks=self.checks)
        strategy = plan.primary
        adapter = self.design(strategy, self.levels()[1])
        if adapter.refusal:
            return Outcome.refuse(plan, spec, adapter.refusal, self.checks)
        report = {
            "status": select.IDENTIFIED,
            "strategy": strategy,
            "estimand": spec.estimand,
            "estimate": None,
            "design": adapter.design,
            "multiverse_not_run": list(plan.multiverse),
            "notes": [NOT_ESTIMATED],
        }
        if self.checks is not None:
            report["dag"] = dict(self.checks)
        decision = tier.Assignment(
            tier=qualification.Tier.UNVERIFIED,
            status="identified",
            conditions=dict.fromkeys(tier.CONDITIONS, False),
            reasons=(NOT_ESTIMATED,),
            action="downgrade_tier",
        )
        return Outcome.assemble(
            plan,
            spec,
            report,
            {"ran": False, "note": NOT_ESTIMATED},
            {"holds": None, "note": NOT_ESTIMATED},
            decision,
            strategy,
            select.STRATEGIES[strategy].prerequisites(spec),
        )
