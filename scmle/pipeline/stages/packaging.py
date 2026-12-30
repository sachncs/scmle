"""The packaging stage, which assembles the `RunResult`."""

import dataclasses
import logging
from typing import ClassVar

from scmle.artifacts import report
from scmle.artifacts import results
import scmle.artifacts.bundle
from scmle.contracts import lineage
from scmle.contracts import records
from scmle.contracts import signing
from scmle.contracts import tasks
import scmle.data.reference
from scmle.governance import attestation
from scmle.governance import ledger
from scmle.governance import model_card
from scmle.inference import novelty
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import pacing
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import tracing
import scmle.runtime.state

logger = logging.getLogger(__name__)

PARITY_ROWS = 200
STAMPED = frozenset(
    {
        lineage.Kind.CURATION.value,
        lineage.Kind.EVALUATION.value,
        lineage.Kind.EXPLANATION.value,
    }
)
"""Evidence-graph kinds whose file digest covers a wall-clock stamp.

Not a threshold but a census: the nodes whose file digests differed
between two clean runs of the same project on the same input (the curation
report, `evaluation.json` and the explanation pages each carry the time
they were written). Their digests are left out of the package's summary;
the evaluation's content is digested from the record itself, stamps left
out (`products.Canon.untimed`), and the curation and explanations are made from
the split and the model, whose nodes keep their digests."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Package(products.Derived):
    """The signed bundle and the run's result; the run is then complete.

    Attributes:
        bundle: The packaged model.
        result: The run's result.
        graph: The graph of the run's evidence.
        evaluation: The evaluation record at its current layout.
    """

    bundle: scmle.artifacts.bundle.Bundle | None
    result: results.Run | None
    graph: lineage.Graph
    evaluation: records.Layout | None

    def summary(self) -> object:
        """The evidence graph and the evaluation record, stamps left out.

        Each graph node keeps its digest unless its file carries a
        wall-clock stamp (`STAMPED`). The evaluation keeps everything but
        its stamps and readings (`products.Canon.untimed`) and the release
        attestation's digests, which hash documents the record already
        holds (the SBOM with its build time among them).

        Returns:
            The graph and the evaluation.
        """
        graph = self.graph.encode()
        graph["nodes"] = [
            {
                key: value
                for key, value in node.items()
                if key != "digest" or node.get("kind") not in STAMPED
            }
            for node in graph["nodes"]
        ]
        evaluation = dict(self.evaluation or {})
        release = dict(evaluation.get("release") or {})
        attestation = dict(release.get("attestation") or {})
        attestation.pop("digests", None)
        if attestation:
            release["attestation"] = attestation
        if release:
            evaluation["release"] = release
        return {"graph": graph, "evaluation": evaluation}


class Packaging(tracing.Tracing):
    """Writes the model bundle, leaderboard and report."""

    recorded: ClassVar[str] = "PackageStage"
    requires: ClassVar[tuple[type, ...]] = (assessment.Assessment,)
    makes: ClassVar[type[products.Product] | None] = Package
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.PACKAGING
    )

    def describe(
        self,
        board: engine.Board,  # noqa: ARG002 -- Stage.describe
    ) -> str:
        """Names the stage.

        Args:
            board: The run's board; not consulted.

        Returns:
            The text "write bundle and reports".
        """
        return "write bundle and reports"

    def execute(self, board: engine.Board) -> Package:
        """Packages artifacts and assembles the `RunResult`.

        Builds the model bundle with its conformal, quantile and coverage
        evidence, saves it, and writes the model card and attestation, then
        publishes the result (`publish`). The fits stop at their deadline
        (`cost.Schedule.halt`); building, saving and certifying the bundle
        always complete. Each step is timed, and a stage ending past the
        run's end is noted (`pacing.Watch`). The stages build the evaluation
        record under the long names of its parts; it is spelled in its stored
        layout (`results.Evaluation.write`) before the result is made.

        Args:
            board: The run's board; read only (`Package.apply` sets it).

        Returns:
            The bundle, result, evidence graph and evaluation record.
        """
        store = board.services.workspace
        partition = board.get(profiling.Partition)
        split = partition.split
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        evaluation = products.Product.require(
            board.get(assessment.Exam).evaluation, "evaluation"
        )
        watch = pacing.Watch.begin(
            board, self.recorded, board.services.governor.until("finish")
        )
        bundle = watch.run("assemble", self.assemble, board)
        evaluation.update(
            watch.run("probe", self.probe, board, selected).entries()
        )
        bundle.conformal = watch.run(
            "conformalise", self.conformalise, board, selected, bundle
        )
        bundle.quantile = watch.run("bracket", self.bracket, board)
        watch.run("settle", self.settle, board, bundle)
        if partition.task is tasks.Task.FORECAST:
            evaluation["forecast_backtest"] = watch.run(
                "forecast", self.forecast, board, selected
            )
            board.journal.write(
                "diagnostics/forecast_backtest.json",
                evaluation["forecast_backtest"],
            )
        uncertainty = watch.run("gauge", self.gauge, board, bundle)
        uncertainty.equip(bundle)
        evaluation.update(uncertainty.entries())
        bundle.novelty = watch.run(
            "novelty",
            novelty.Strangeness.fit,
            split.features,
            bundle.schema.numeric,
            bundle.schema.categorical,
            board.services.spec.validation.seed,
        )
        watch.run("save", bundle.save, store.path("model"))
        watch.run("certify", self.certify, board, bundle, evaluation)
        watch.run("release", self.release, board, store, evaluation)
        return self.publish(
            board, bundle, results.Evaluation.write(evaluation), watch
        )

    def publish(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
        evaluation: records.Layout,
        watch: pacing.Watch,
    ) -> Package:
        """Writes the leaderboard, report, evaluation and evidence graph.

        The leaderboard and report come first, so that the resource limits
        (`limits`) and the notes of work skipped or late (`skipped`) are
        read after every step of packaging but writing the evaluation and
        its graph, which take milliseconds: a packaging overrun is
        recorded in `evaluation.json` and the result.

        Args:
            board: The run's board.
            bundle: The saved bundle.
            evaluation: The evaluation record at its current layout.
            watch: The stage's watch, closed here.

        Returns:
            The bundle, result, evidence graph and evaluation record.
        """
        store = board.services.workspace
        result = results.Run(
            identifier=store.run,
            directory=store.directory,
            state=scmle.runtime.state.Progress.COMPLETED.value,
            plan=products.Product.require(
                board.get(planning.Blueprint).plan, "plan"
            ),
            profile=board.get(profiling.Partition).profile,
            trials=board.journal.trials,
            model=products.Product.require(
                board.get(selecting.Choice).selected, "selected"
            ).model,
            evaluation=evaluation,
            bundle=bundle,
            diagnostics=board.get(examination.Readings).diagnostics,
        )
        with watch.lap("report"):
            ranking = result.leaderboard()
            ranking.to_parquet(store.path("leaderboard.parquet"), index=False)
            store.save("report.html", report.Renderer().render(result, ranking))
        watch.close()
        evaluation["limits"] = board.services.governor.report()
        evaluation["skipped"] = list(board.journal.skipped)
        store.write("evaluation.json", evaluation)
        graph = self.trace(board, store)
        record = graph.encode()
        record["graph_digest"] = graph.digest()
        store.write("evidence_graph.json", record)
        board.journal.track(artifacts=self.lineage(store))
        logger.info("run packaged with %d trial(s)", len(result.trials))
        return Package(
            bundle=bundle, result=result, graph=graph, evaluation=evaluation
        )

    def assemble(self, board: engine.Board) -> scmle.artifacts.bundle.Bundle:
        """Builds the model bundle of the final pipeline.

        The labels the model's outputs decode to are the kind's
        (`kinds.Kind.decode`).

        Args:
            board: The run's board, holding the model to serve, the
                split, the selection and the evaluation, and the intake.

        Returns:
            The bundle, before its conformal, quantile and novelty evidence.
        """
        partition = board.get(profiling.Partition)
        split = partition.split
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        exam = board.get(assessment.Exam)
        evaluation = products.Product.require(exam.evaluation, "evaluation")
        profile = partition.profile
        intake = board.get(ingestion.Intake)
        readings = board.get(examination.Readings)
        return scmle.artifacts.bundle.Bundle.create(
            exam.shipped if exam.shipped is not None else exam.pipeline,
            profile.plan,
            split.features,
            board.services.spec.data.target,
            partition.task.value,
            partition.metric.name,
            selected.model,
            model_params=selected.params,
            strategy=selected.strategy,
            decision_threshold=(evaluation["decision"] or {}).get("threshold"),
            graph_fingerprint=board.services.spec.derivation.fingerprint()
            if board.services.spec.derivation.nodes
            else "",
            group_column=board.services.spec.data.group,
            time_column=board.services.spec.data.time,
            history_source=partition.frame,
            class_labels=intake.kind.decode(
                board.get(labelling.Resolution).labels
            ),
            seed=board.services.spec.validation.seed,
            configuration=board.services.spec.digest(),
            dataset=intake.manifest.digests["data"],
            split=split.manifest.fingerprint,
            reference=scmle.data.reference.Baseline.build(
                split.features,
                profile.plan,
                products.Product.require(readings.scores, "reference_scores"),
                str(
                    products.Product.require(
                        readings.scores,
                        "reference_scores",
                    ).name
                ),
                evaluation["test_metrics"],
            ),
        )

    def certify(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
        evaluation: records.Layout,
    ) -> None:
        """Writes the model card, attestation and access records of a bundle.

        Args:
            board: The run's board.
            bundle: The saved bundle.
            evaluation: The evaluation record; gains the card, reliability
                plan, SBOM, provenance, attestation, explanation evidence and
                round-trip check.
        """
        store = board.services.workspace
        partition = board.get(profiling.Partition)
        split = partition.split
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        profile = partition.profile
        card = model_card.Card.assemble(
            board.get(ingestion.Intake).manifest,
            profile,
            bundle,
            evaluation,
            scmle.artifacts.bundle.Manifest.checksum(
                store.path(f"model/{scmle.artifacts.bundle.MANIFEST_FILE}")
            ),
        )
        evaluation["model_card"] = card.encode()
        store.write("model_card.json", card.encode())
        evaluation["reliability_plan"] = self.persist(store)
        evaluation["sbom"] = self.inventory(store, bundle)
        evaluation["provenance"] = self.notarise(board, store, bundle)
        attested = attestation.Attestation.assemble(
            evaluation["provenance"],
            evaluation["sbom"],
            signing_key=signing.Signer.keying(None),
        ).encode()
        evaluation["release_attestation"] = attested
        store.write("release_attestation.json", attested)
        evaluation["explanation_evidence"] = self.explain(board, store)
        evaluation["artifact_verification"] = bundle.roundtrip(
            store.path("model"), split.features.head(PARITY_ROWS)
        )
        store.write(
            "diagnostics/data_access.json",
            ledger.Access(
                split=split,
                trials=board.journal.trials,
                opens=int(split.test.opened),
                threshold=evaluation["decision"] is not None,
            ).compose(),
        )
        store.write(
            "diagnostics/decision_log.json",
            {
                "plan": [
                    d.encode()
                    for d in products.Product.require(
                        board.get(planning.Blueprint).plan, "plan"
                    ).decisions
                ],
                "outcomes": [d.encode() for d in board.journal.outcomes],
                "selection": {
                    "model": selected.model,
                    "strategy": selected.strategy,
                    "params": selected.params,
                    "policy": board.services.policy.description,
                },
            },
        )
