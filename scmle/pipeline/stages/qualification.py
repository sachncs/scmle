"""Robustness qualification of a charter run's exploration."""

import dataclasses
import logging
from typing import Any

from scmle.assurance.charter import contracts
import scmle.assurance.framing.claim
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import governed
from scmle.assurance.robustness import html_report
from scmle.assurance.robustness import periods
from scmle.assurance.robustness import prefilter
import scmle.assurance.robustness.qualify
import scmle.assurance.robustness.report
import scmle.assurance.robustness.stability
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import screening
from scmle.pipeline.stages import surveying

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Robustness(products.Derived):
    """The verdicts of the stability and shift assessment of a charter run.

    Its reports are in the run directory.

    Attributes:
        stability: The stability report's status.
        shift: The shift report's status.
        gate: The stability gate's level.
        forward: The forward (time-ordered) check's status.
        fragile: The survivors judged fragile.
    """

    stability: str
    shift: str
    gate: str
    forward: str
    fragile: tuple[str, ...] = ()

    def summary(self) -> object:
        """What the assessment concluded.

        Returns:
            The fields, as JSON-ready data.
        """
        return dataclasses.asdict(self)


class Qualification(screening.Screening):
    """Robustness and stability qualification of the exploration.

    Part of `Profiling`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def publish(
        self,
        board: engine.Board,
        run: governed.Governance,
        runner: confirm.Docket | None,
    ) -> None:
        """Writes the report files of the registered claims.

        If `C` could not test the baseline claim (no confirmation set, or a
        failure), its document is written as not evaluated rather than left
        out. The emitted event lists the status of every registered claim.

        Args:
            board: The run's board that stores the documents.
            run: The governed run, holding the confirmation's documents.
            runner: The claim runner, or None if no claim was registered, in
                which case nothing is written.
        """
        if runner is None:
            return
        documents = dict(run.confirmation.documents)
        status = {
            claim: record["status"]
            for claim, record in (run.confirmation.registered or {}).items()
        }
        if scmle.assurance.framing.claim.DOCUMENT not in documents and any(
            i.kind == scmle.assurance.framing.claim.KIND
            for i in runner.registered
        ):
            documents[scmle.assurance.framing.claim.DOCUMENT] = {
                "schema_version": 1,
                "status": confirm.NOT_EVALUATED,
                "issued": False,
                "reasons": [
                    "the confirmation set was not available to test the claim"
                ],
            }
        for name, document in documents.items():
            board.journal.write(name, document)
        board.journal.emit(
            "claims.registered",
            "registered claims were evaluated on the one opening of C",
            tuple(documents),
            {"status": status},
        )

    def stress(
        self,
        board: engine.Board,
        task: tasks.Task,
        charter: contracts.Charter,
        view: Any,
        survivors: tuple[str, ...],
    ) -> scmle.assurance.robustness.qualify.Robustness:
        """Assesses the stability of the survivors and shift from a reference.

        Reads the exploration view and the data spec's reference sample, if
        any; never `C` and never `F`. It runs between exploration and the
        opening of `C`, so its inputs are exploration rows only.

        Args:
            board: The run's board, holding the profile and specification.
            task: The resolved task.
            charter: The analysis charter, supplying the stability rule, seed
                and multiverse choices.
            view: The exploration view (features and target).
            survivors: Columns that survived exploration.

        Returns:
            The stability and shift assessment of the survivors, with each
            time period of the exploration rows compared with the first.
        """
        data = board.services.spec.data
        plan = board.get(surveying.Portrait).profile.plan
        candidates = [*plan.numeric, *plan.categorical]
        codes = explore.Target(
            values=view.target, classification=task.classification
        ).vectorize()
        kind = explore.Target(
            values=view.target, classification=task.classification
        ).classify()
        reference = (
            tabular.Loader().load(data.reference) if data.reference else None
        )
        rules = charter.rules
        found = scmle.assurance.robustness.qualify.Stage(
            features=view.features,
            codes=codes,
            survivors=list(survivors),
            multiclass=kind == explore.MULTICLASS,
            choices=charter.multiverse,
            seed=charter.seed,
            permutations=charter.budget.permutations,
            strata=governed.Governance.stratify(
                view.features, data.group, data.time
            ),
            reference=reference,
            candidates=candidates,
            sensitive=tuple(board.services.spec.fairness.sensitive),
            temporal=bool(data.time),
            rule=(
                scmle.assurance.robustness.stability.DEFAULT_RULE
                if rules is None
                else scmle.assurance.robustness.stability.Thresholds(
                    agreement=rules.agreement,
                    band=rules.band,
                    exclusion=rules.exclusion,
                )
            ),
        ).run()
        drift = periods.Periods.assess(view.features, data.time, candidates)
        return dataclasses.replace(found, drift=drift)

    def assess(
        self,
        board: engine.Board,
        stage: prefilter.Prefilter,
    ) -> Robustness:
        """Writes the stability and shift reports and the EDA page.

        The files are `stability_report.json`, `shift_report.json` and
        `eda_report.html`.

        The assessment itself ran as the second stage, before `C` was
        opened, on the exploration set only. Without a reference sample the
        shift status is `unverifiable`, never `pass`. Fragile survivors were
        withdrawn from the confirmation only if the charter's rules ask for
        it and the stability rule is certified for its thresholds; the
        report says which.

        Args:
            board: The run's board that stores the reports.
            stage: The stability stage, holding the assessment it ran.

        Returns:
            The verdicts the reports state.
        """
        found = stage.found
        assert found is not None  # noqa: S101 -- scout always runs the stage (tests/unit/test_unreachable_gates.py) # nosec B101
        stability = scmle.assurance.robustness.report.Stability(
            found=found, note=stage.note if stage.requested else None
        ).encode()
        shift = scmle.assurance.robustness.report.Shift(found=found).encode()
        scmle.assurance.robustness.report.Stability.check(stability)
        scmle.assurance.robustness.report.Shift.check(shift)
        board.journal.write("stability_report.json", stability)
        board.journal.write("shift_report.json", shift)
        board.journal.save(
            "eda_report.html",
            html_report.Page(stability=stability, shift=shift).render(),
        )
        board.journal.emit(
            "robustness.completed",
            "stability and shift were assessed on the exploration set",
            ("stability_report.json", "shift_report.json", "eda_report.html"),
            {
                "stability": stability["status"],
                "stability_counts": stability["counts"],
                "fragile": list(found.fragile),
                "stability_gate": found.gate.value,
                "stability_filter": stage.note,
                "shift": shift["status"],
                "shift_reason": shift["reason"],
                "forward": found.forward.status,
            },
        )
        logger.info(
            "robustness assessed: stability %s, shift %s, %d fragile",
            stability["status"],
            shift["status"],
            len(found.fragile),
        )
        return Robustness(
            stability=stability["status"],
            shift=shift["status"],
            gate=found.gate.value,
            forward=found.forward.status,
            fragile=tuple(found.fragile),
        )
