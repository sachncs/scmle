"""Causal identification of a charter run's primary claim."""

import dataclasses
import logging
from typing import Any

from scmle.assurance.admissibility import qualify
from scmle.assurance.charter import contracts
from scmle.assurance.framing import draft
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
from scmle.causal import claim
import scmle.causal.identification.run.analysis
import scmle.causal.identification.run.documents
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import qualification

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimand(products.Derived):
    """The identified causal claim of a charter run.

    Its documents are in the run directory.

    Attributes:
        status: The claim's status (`causal_claims.json`).
        tier: The claim's evidence tier.
        estimated: Whether it was estimated on the single opening of `C`
            (otherwise only the design was diagnosed on `X`).
    """

    status: str
    tier: str
    estimated: bool

    def summary(self) -> object:
        """What the identification concluded.

        Returns:
            The fields, as JSON-ready data.
        """
        return dataclasses.asdict(self)


class Identification(qualification.Qualification):
    """The causal claim grounded, stated and identified.

    Part of `Profiling`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def ground(
        self,
        board: engine.Board,
        charter: contracts.Charter,
        view: Any,
    ) -> None:
        """Checks that the charter's words name real columns.

        Reads the column names of the exploration view and the target
        column, never row values. Writes `framing_link.json`. The result is
        descriptive: a name that matches no column is `unresolved`, and
        nothing in the run is gated on it.

        Args:
            board: The run's board that stores the report.
            charter: The analysis charter whose target, moment and unit are
                matched.
            view: The exploration view, supplying the column names.
        """
        data = board.services.spec.data
        columns = [*view.features.columns, data.target]
        document = draft.Request.linkage(charter, columns)
        board.journal.write("framing_link.json", document)
        board.journal.emit(
            "framing.completed",
            "the charter's target, moment and unit were matched to columns",
            ("framing_link.json",),
            {k: v["status"] for k, v in document["fields"].items()},
        )

    def hypothesise(
        self,
        board: engine.Board,
        charter: contracts.Charter,
        view: Any,
        graph: Any,
        found: qualify.Qualification,
    ) -> confirm.Docket | None:
        """Registers the primary causal hypothesis for the one opening.

        The strategy is chosen from the charter and the declared DAG alone.
        The estimate, the falsification battery, the replication, the
        sensitivity assessment and the tier are computed on the frame the
        confirmation releases, in the same opening that tests the bivariate
        family; nothing opens `C` for them.

        Args:
            board: The run's board, supplying the target name.
            charter: The analysis charter, with its causal block and budget.
            view: The exploration view (features and target).
            graph: The declared DAG, or None.
            found: The exploration qualification, whose DAG checks are
                copied into the report.

        Returns:
            The claim runner, or None for a predictive charter and for a
            charter no strategy identifies (no estimate can exist).
        """
        block = charter.estimand.causal
        if block is None:
            return None
        primary = claim.Claim.identified(block, charter.budget, graph)
        if primary is None:
            return None
        frame = view.features.copy()
        frame[board.services.spec.data.target] = view.target
        return primary.docket(
            frame,
            board.services.spec.data.target,
            seed=charter.seed,
            checks=found.dag,
            scope=charter.digest,
        )

    def identify(
        self,
        board: engine.Board,
        charter: contracts.Charter,
        view: Any,
        run: governed.Governance,
        graph: Any,
        found: qualify.Qualification,
    ) -> Estimand | None:
        """Reports the identification of a causal charter.

        Runs only when the charter's estimand carries a causal block. When the
        confirmation evaluated the registered claim, its five report files
        were written with the other registered claims, bound to the ledger
        head, and only the event is emitted here. Otherwise (no strategy
        identifies the charter, no confirmation set exists, or the claim could
        not be evaluated) the strategy is chosen from the charter, the design
        is diagnosed on `X`, the returned documents are written and the claim
        is `unverified` or `not_identified` with no estimate.

        Args:
            board: The run's board that stores the documents.
            charter: The analysis charter.
            view: The exploration view (features and target).
            run: The governed run, holding the confirmation's documents.
            graph: The declared DAG, or None.
            found: The exploration qualification, whose DAG checks are used.

        Returns:
            The identified claim, or None for a predictive charter.
        """
        block = charter.estimand.causal
        if block is None:
            return None
        documents = run.confirmation.documents
        if claim.FILE in documents:
            claims = documents[claim.FILE]
            board.journal.emit(
                "identification.completed",
                f"causal claim status {claims['status']}, tier {claims['tier']}"
                " (estimated on the single opening of C)",
                tuple(scmle.causal.identification.run.documents.DOCUMENTS),
                {
                    "status": claims["status"],
                    "tier": claims["tier"],
                    "estimated_on_c": True,
                },
            )
            return Estimand(
                status=claims["status"], tier=claims["tier"], estimated=True
            )
        frame = view.features.copy()
        frame[board.services.spec.data.target] = view.target
        outcome = scmle.causal.identification.run.analysis.Identification(
            spec=block,
            x=frame,
            budget=charter.budget,
            dag=graph,
            seed=charter.seed,
            checks=found.dag,
        ).diagnose()
        for name, document in outcome.documents.items():
            board.journal.write(name, document)
        claims = outcome.documents["causal_claims.json"]
        board.journal.emit(
            "identification.completed",
            f"causal claim status {claims['status']}, tier {claims['tier']}",
            tuple(outcome.documents),
            {
                "status": claims["status"],
                "tier": claims["tier"],
                "estimated_on_c": False,
            },
        )
        logger.info("the causal claim was diagnosed on X alone")
        return Estimand(
            status=claims["status"], tier=claims["tier"], estimated=False
        )
