"""Release evaluation against explicit success criteria.

Whenever `problem.criteria` is declared, the default release gate set of
plan/research/ml_testing.md section 3.2 rules beside the criteria: it reads
the run's holistic assessment from the evaluation record (`ASSESSMENT`),
configured from `assurance.gates`, the fairness bars and the release facts,
with the opt-outs of `assurance.optout`, which the release verdict records
with their reasons. A diagnostic gate may name only a diagnostic the run
produces (`Catalogue`), and it reads the report suite's reports and the
holistic probes' verdicts alike.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import Self

import scmle.artifacts.bundle
from scmle.contracts import records
from scmle.contracts import signing
from scmle.contracts import tasks
import scmle.contracts.evaluation
import scmle.contracts.evidence
from scmle.evaluation import policies
import scmle.evaluation.holistic.assessment
from scmle.evaluation.release import assessment
from scmle.evaluation.release import gating
from scmle.evaluation.release import guard
import scmle.evaluation.release.verdict
from scmle.governance import attestation
from scmle.pipeline import engine
from scmle.pipeline import suite
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import profiling

logger = logging.getLogger(__name__)

# The evaluation record's key for the encoded holistic assessment
# (`holistic.Assessment.encode`), which the summary stage writes and the
# default release gates rule on.
ASSESSMENT = "assessment"
# Whether an unassessable fairness gate blocks release. Derivation:
# ml_testing.md section 3.2 lets it block only a fairness claim unless the
# user requires a fairness verdict, and the configuration declares no such
# requirement, so it does not block.
REQUIRED = False
# The differential-privacy epsilon the release advertises. Derivation: no
# scmle learner trains with differential privacy, so none is claimed and
# the DP gate (G13, G14) is exempt.
CLAIMED = None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Catalogue:
    """The diagnostics a run produces for its task, derived from what runs.

    Nothing is listed by hand: the names are the report diagnostics of the
    suite (`suite.Suite.lineup`) and the holistic probes the lineup runs
    (`holistic.assessment.Lineup`: the default suite and the opt-in groups
    declared), each defined for the task. A probe registered under its
    catalogue id is therefore a diagnostic a release gate may name, and a
    retired diagnostic no longer is.

    Attributes:
        task: The run's task.
        extended: The opt-in groups declared, by name, with their budgets
            (`assurance.extended.chosen()`).
    """

    task: tasks.Task
    extended: Mapping[str, float | None] = dataclasses.field(
        default_factory=dict
    )

    def reports(self) -> frozenset[str]:
        """The report diagnostics the suite runs for the task.

        Returns:
            Their names.
        """
        return frozenset(
            member.name
            for member in suite.Suite.lineup().members
            if self.task in member.tasks
        )

    def probes(self) -> frozenset[str]:
        """The holistic probes the lineup runs for the task.

        A probe whose opt-in group is not declared, a package test and a
        probe that no row of the catalogue names are left out: their
        verdicts are recorded, but they never run.

        Returns:
            Their names (each one's diagnostics file stem).
        """
        lineup = scmle.evaluation.holistic.assessment.Lineup.choose(
            self.extended
        )
        lineup.load()
        return frozenset(
            slot.name
            for slot in lineup.slots()
            if not slot.reason and self.task in slot.kind.tasks
        )

    def names(self) -> frozenset[str]:
        """Every diagnostic produced for the task.

        Returns:
            The report diagnostics and the probes.
        """
        return self.reports() | self.probes()

    @classmethod
    def declared(cls, board: engine.Board) -> Self:
        """The catalogue of a run.

        Args:
            board: The run's board, holding the task and `assurance`.

        Returns:
            The catalogue of the run's task and declared opt-in groups.
        """
        return cls(
            task=board.get(profiling.Partition).task,
            extended=board.services.spec.assurance.extended.chosen(),
        )

    @staticmethod
    def verdicts(evaluation: records.Layout) -> dict[str, records.Layout]:
        """The holistic probes' verdicts, as diagnostic reports.

        Each verdict layout carries `status` and `available`, which a
        diagnostic gate reads (`release.assessment.Diagnostics.adjudge`).
        No probe shares a name with a report (`summary.Audit.write`).

        Args:
            evaluation: The evaluation document; its `ASSESSMENT` entry is
                the encoded holistic assessment.

        Returns:
            Probe name to its encoded verdict; empty when the record holds
            no assessment.
        """
        layout = evaluation.get(ASSESSMENT)
        if layout is None:
            return {}
        found = scmle.evaluation.holistic.assessment.Assessment.decode(layout)
        return found.layouts()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """The release verdict: the policy, its outcome and the evidence.

    Attributes:
        policy: The derived evaluation policy, or None when no success
            criteria were declared.
        outcome: The release evaluation record.
        evidence: The evidence index record.
    """

    policy: records.Layout | None
    outcome: records.Layout
    evidence: records.Layout

    def entries(self) -> records.Layout:
        """The evaluation record's release entries, in record order.

        Returns:
            The release policy, evaluation and evidence entries.
        """
        return {
            "release_policy": self.policy,
            "release_evaluation": self.outcome,
            "release_evidence": self.evidence,
        }


class Releasing(interface.Stage):
    """The success criteria evaluated against the release evidence.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def index(
        self,
        board: engine.Board,
        store: Any,
        policy: scmle.contracts.evaluation.Criteria,
    ) -> scmle.contracts.evidence.Index:
        """Collects accepted evidence for artifacts already written.

        Acceptance is deliberately narrow: an automated record is accepted
        only when the referenced artifact exists and its digest is captured.
        The evidence limitation records that an independent human review is
        not represented by this automated run.

        Args:
            board: The run's board, supplying the manifest, task and
                configuration hash.
            store: The run store holding the artifacts.
            policy: The evaluation policy, naming the evidence references that
                a release requires.

        Returns:
            An index with one accepted record for each required reference whose
            artifact exists; missing artifacts are omitted.
        """
        manifest = board.get(ingestion.Intake).manifest
        inputs = {
            "snapshot_id": manifest.snapshot or manifest.digests["data"],
            "config_hash": board.services.spec.digest(),
        }
        records: list[scmle.contracts.evidence.Record] = []
        for reference in assessment.Assessment(policy=policy).citations():
            path = store.path(reference)
            if not path.exists():
                continue
            records.append(
                scmle.contracts.evidence.Record(
                    criterion=reference,
                    claim=(
                        f"artifact exists and matches run output: {reference}"
                    ),
                    scope={
                        "task": board.get(profiling.Partition).task.value,
                        "modality": manifest.modality,
                    },
                    inputs=inputs,
                    command=("scmle automated release evidence collector"),
                    artifact={
                        "path": reference,
                        "sha256": scmle.artifacts.bundle.Manifest.checksum(
                            path
                        ),
                    },
                    result=scmle.contracts.evidence.Outcome.PASS,
                    reviewer="scmle.automation",
                    observed=board.services.clock.now().isoformat(),
                    limitations=(
                        (
                            "automated artifact-presence and digest check; "
                            "independent human review is not represented"
                        ),
                    ),
                    decision=scmle.contracts.evidence.Disposition.ACCEPTED,
                )
            )
        return scmle.contracts.evidence.Index(records)

    def release(
        self,
        board: engine.Board,
        store: Any,
        evaluation: records.Layout,
    ) -> None:
        """Records the release verdict (`judge`) in the evaluation document.

        The holistic assessment the verdict rules on is the one the card
        reconciled (`ASSESSMENT`), so it is written again to
        `diagnostics/assessment.json` first: the file and the result's
        assessment are the same record.

        Args:
            board: The run's board, holding the task, metric and diagnostics.
            store: The run store receiving the files.
            evaluation: The evaluation document, which must already hold the
                test metrics; the release policy, evaluation and evidence
                entries are added to it.
        """
        reconciled = evaluation.get(ASSESSMENT)
        if reconciled is not None:
            store.write("diagnostics/assessment.json", reconciled)
        evaluation.update(self.judge(board, store, evaluation).entries())

    def judge(
        self,
        board: engine.Board,
        store: Any,
        evaluation: records.Layout,
    ) -> Verdict:
        """Evaluates explicit success criteria against release evidence.

        Writes the release policy, evidence and evaluation files into the run
        store. When no success criteria were declared, the verdict is blocked
        with status `policy_not_declared` and only `release_evaluation.json`
        is written; thresholds are never invented from observed metrics.
        Otherwise the default release gates (`gate`) rule on the holistic
        assessment beside the criteria, a missing assessment blocks, and the
        outcome is also gated by the reliability plan, the release
        attestation and the evidence index, which is signed when a signing
        key is configured. A diagnostic gate reads the reports and the
        probes' verdicts the run produces (`Catalogue`).

        Args:
            board: The run's board, holding the task, metric and diagnostics.
            store: The run store receiving the files.
            evaluation: The evaluation document, read only; it must already
                hold the test metrics.

        Returns:
            The verdict.

        Raises:
            UnsupportedError: If a diagnostic gate names a diagnostic the
                run does not produce for its task.
        """
        metric = board.get(profiling.Partition).metric
        policy = policies.Policy(
            task=board.get(profiling.Partition).task,
            metric=metric.name,
            greater=metric.maximize,
            criteria=board.services.spec.problem.criteria,
        ).derive()
        if policy is None:
            return self.abstain(store)
        policy.confine(Catalogue.declared(board).names())
        index = self.index(board, store, policy)
        key = signing.Signer.keying(None)
        if key is not None:
            index.sign(key)
        declared = {metric.name for metric in policy.metrics}
        measured = {
            name: value
            for name, value in evaluation["test_metrics"].items()
            if name in declared
        }
        readings = board.get(examination.Readings)
        gates = self.gate(board, evaluation)
        reports = {**readings.diagnostics, **Catalogue.verdicts(evaluation)}
        outcome = scmle.evaluation.release.verdict.Verdict.assess(
            policy, measured, reports, index, gating=gates
        )
        outcome = guard.Holistic(assessed=gates is not None).check(outcome)
        outcome = guard.Faults(plan=evaluation.get("reliability_plan")).check(
            outcome
        )
        verification = self.vouch(evaluation)
        outcome = guard.Attestation(
            record=evaluation.get("release_attestation"),
            verified=verification,
        ).check(outcome)
        countersigned = key is not None and index.verify(key)
        outcome = guard.Countersignature(
            index=index, verified=countersigned
        ).check(outcome)
        verdict = Verdict(
            policy=policy.model_dump(mode="json"),
            outcome=outcome.encode(),
            evidence=index.encode(),
        )
        store.write("evaluation_policy.json", policy.model_dump(mode="json"))
        store.write("release_evidence.json", index.encode())
        store.write("release_evaluation.json", outcome.encode())
        return verdict

    def gate(
        self, board: engine.Board, evaluation: records.Layout
    ) -> gating.Gating | None:
        """The default release gate set, configured for this release.

        The variables are `assurance.gates`, the fairness bars
        (`fairness.parity`, `fairness.opportunity`, `fairness.impact`) and
        the release facts: probabilities are served when the task
        classifies, explanations are published when the run wrote
        explanation evidence, and no DP epsilon is claimed (`CLAIMED`).
        The opt-outs are `assurance.optout`.

        Args:
            board: The run's board, holding the task and configuration.
            evaluation: The evaluation document; its `ASSESSMENT` entry is
                the encoded holistic assessment.

        Returns:
            The gating over the assessment's coverage matrix, or None when
            the evaluation record holds no assessment.
        """
        layout = evaluation.get(ASSESSMENT)
        if layout is None:
            logger.info("no holistic assessment, so the default gates block")
            return None
        found = scmle.evaluation.holistic.assessment.Assessment.decode(layout)
        spec = board.services.spec
        variables = {
            **spec.assurance.gates.model_dump(),
            "parity": spec.fairness.parity,
            "opportunity": spec.fairness.opportunity,
            "impact": spec.fairness.impact,
            "served": board.get(profiling.Partition).task.classification,
            "published": bool(evaluation.get("explanation_evidence")),
            "claimed": CLAIMED,
        }
        return gating.Gating.configure(
            found.table,
            variables=variables,
            optouts=spec.assurance.optout,
            required=REQUIRED,
        )

    def abstain(self, store: Any) -> Verdict:
        """A release blocked because no success criteria were declared.

        Args:
            store: The run store receiving `release_evaluation.json`.

        Returns:
            The blocked verdict, with no policy and no evidence.
        """
        record = {
            "status": "policy_not_declared",
            "passed": False,
            "blocked": True,
            "blockers": [
                (
                    "no explicit success criteria were declared; release "
                    "thresholds were not invented from observed metrics"
                ),
            ],
            "findings": [],
        }
        store.write("release_evaluation.json", record)
        return Verdict(
            policy=None,
            outcome=record,
            evidence={"records": [], "ready": False},
        )

    def vouch(self, evaluation: records.Layout) -> bool:
        """Verifies the release attestation against the provenance and SBOM.

        Args:
            evaluation: The evaluation document holding the attestation,
                provenance and SBOM.

        Returns:
            Whether the attestation verifies; False when it cannot be read.
        """
        try:
            attested = attestation.Attestation.decode(
                evaluation["release_attestation"]
            )
            return attested.verify(
                evaluation["provenance"],
                evaluation["sbom"],
                signing_key=signing.Signer.keying(None),
            )
        except (KeyError, TypeError, ValueError) as error:
            # handled: verification=False fed to attestation gate, which
            # blocks; the reason is logged, not discarded (ERR-4)
            logger.warning(
                "release attestation could not be checked (%s: %s); the "
                "release is blocked",
                type(error).__name__,
                error,
            )
            return False
