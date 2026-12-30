"""The ingest stage: reading, validating and admitting the data."""

import dataclasses
import json
import logging
from typing import ClassVar

import pandas

from scmle.contracts import errors
from scmle.contracts.data import provenance
from scmle.data import feature_graph
from scmle.data.readers import streaming
from scmle.data.readers import tabular
import scmle.data.readers.registry
from scmle.pipeline import engine
from scmle.pipeline import kinds
from scmle.pipeline import products
from scmle.pipeline.stages import interface
from scmle.preparation import forecasting
import scmle.runtime.state

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Intake(products.Derived):
    """The ingested rows and their identity; read again on resume.

    Attributes:
        frame: The ingested rows.
        manifest: The dataset's identity.
        notes: Repairs made while reading.
        read: Seconds the read took.
        stream: The chunked source and its totals, when streamed.
        kind: The kind of the rows, which the later stages profile, split
            and decode through; rows given in memory are a table.
    """

    frame: pandas.DataFrame
    manifest: provenance.Manifest
    notes: list[str]
    read: float
    stream: tuple[streaming.Feed, streaming.Totals] | None
    kind: kinds.Kind = kinds.TABULAR

    def summary(self) -> object:
        """The content and schema digests and the repairs, not the timing.

        Returns:
            The identity of the ingested data.
        """
        return {
            "digests": dict(self.manifest.digests),
            "notes": list(self.notes),
            "streamed": self.stream is not None,
        }


class Ingest(interface.Stage):
    """Reads the dataset and fingerprints it."""

    recorded: ClassVar[str] = "IngestStage"
    makes: ClassVar[type[products.Product] | None] = Intake
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.VALIDATING
    )

    def describe(
        self,
        board: engine.Board,  # noqa: ARG002 -- Stage.describe
    ) -> str:
        """Names the stage.

        Args:
            board: The run's board; not consulted.

        Returns:
            The text "ingest dataset".
        """
        return "ingest dataset"

    def execute(self, board: engine.Board) -> Intake:
        """Loads the data, records its manifest and applies the feature graph.

        An in-memory input frame is copied; otherwise the data's kind reads
        the source (`kinds.Kind.read`): a table is read whole, or in one
        streaming pass when it exceeds the memory budget. Infinite
        values are treated as missing and noted. The source snapshot and the
        dataset manifest are written. A schema change that is incompatible
        with the stored snapshot, or checkpoints computed on different data,
        raise `ConfigError` (through `enrol` and `forbid`).

        Args:
            board: The run's board; the intake is applied to it, so a
                caller that runs the stage outside the engine finds it there.

        Returns:
            The intake: the rows, their manifest and the read's repairs.

        Raises:
            UnsupportedError: If no in-memory frame was supplied and no kind
                is registered for the declared modality (`kinds.Roster.pick`).
        """
        spec = board.services.spec
        data = spec.data
        started = board.services.clock.monotonic()
        stream = None
        kind: kinds.Kind = kinds.TABULAR
        if board.services.frame is not None:
            frame = board.services.frame.copy(deep=False)
        else:
            kind = kinds.KINDS.pick(data)
            frame, stream = kind.read(spec)
        if data.horizon:
            frame = forecasting.Series(spec=data).augment(frame)
        seconds = board.services.clock.monotonic() - started
        manifest = tabular.Snapshot(frame=frame, uri=data.uri).manifest(
            data.target, data.modality
        )
        self.enrol(board, manifest, frame)
        frame, infinite = tabular.Snapshot(frame=frame).sanitize()
        notes = [
            f"column '{name}': {count} infinite value(s) treated as missing"
            for name, count in infinite.items()
        ]
        if stream is not None:
            totals = stream[1]
            notes.append(
                f"streamed {totals.rows} rows; {totals.sample} "
                f"development rows kept in memory, {totals.locked} rows locked"
            )
        frame = self.graph(board, frame)
        self.forbid(board, manifest)
        board.journal.write("dataset_manifest.json", manifest.encode())
        board.journal.track(
            dataset_id=manifest.identifier, data_hash=manifest.digests["data"]
        )
        made = Intake(
            frame=frame,
            manifest=manifest,
            notes=notes,
            read=seconds,
            stream=stream,
            kind=kind,
        )
        logger.info("dataset ingested")
        made.apply(board)
        return made

    @staticmethod
    def graph(board: engine.Board, frame: pandas.DataFrame) -> pandas.DataFrame:
        """Applies the ordered nodes of the specification's feature graph.

        Args:
            board: The run's board, holding the specification.
            frame: The sanitised rows.

        Returns:
            The rows with the ordered graph columns, or `frame` itself when
            the graph has no nodes.
        """
        data = board.services.spec.data
        graph = board.services.spec.derivation
        if not graph.nodes:
            return frame
        derivation = feature_graph.Graph(nodes=tuple(graph.nodes))
        derivation.validate(set(frame.columns), data)
        ordered = derivation.segregate()[0]
        frame = feature_graph.Temporal(ordered, data.group, data.time).apply(
            frame
        )
        board.journal.emit(
            "features.graph",
            f"feature graph v{graph.version} {graph.fingerprint()}",
            data={
                "fingerprint": graph.fingerprint(),
                "nodes": [n.model_dump(mode="json") for n in graph.nodes],
            },
        )
        return frame

    def enrol(
        self,
        board: engine.Board,
        manifest: provenance.Manifest,
        frame: pandas.DataFrame,
    ) -> None:
        """Records the source identity and refuses incompatible schema changes.

        Adds the snapshot to `source_registry.json` and emits a
        `source.snapshot` event.

        Args:
            board: The run's board, holding the run store.
            manifest: The dataset's identity.
            frame: The loaded data, whose column names and dtypes are recorded.

        Raises:
            ConfigError: If the stored source registry holds an earlier snapshot
                of the source whose schema is incompatible with the new one.
        """
        snapshot = scmle.data.readers.registry.Observation.restore(
            manifest,
            {
                str(name): str(dtype)
                for name, dtype in zip(frame.columns, frame.dtypes, strict=True)
            },
            board.services.clock.now().isoformat(),
        )
        registry = scmle.data.readers.registry.Sources()
        if board.services.store is not None:
            saved = board.services.store.path("source_registry.json")
            if saved.exists():
                registry = scmle.data.readers.registry.Sources.parse(
                    saved.read_text(encoding="utf-8")
                )
        compatibility = registry.compatibility(snapshot)
        if compatibility.previous is not None and not compatibility.compatible:
            logger.debug("the source schema changed incompatibly")
            raise errors.ConfigError(
                "source schema changed incompatibly while resuming: "
                f"{compatibility.encode()}"
            )
        registry.register(snapshot)
        record = registry.encode()
        record["current_snapshot_id"] = snapshot.snapshot
        record["schema_compatibility"] = compatibility.encode()
        board.journal.write("source_registry.json", record)
        board.journal.emit(
            "source.snapshot",
            "source identity and schema evolution recorded",
            ("source_registry.json",),
            {
                "source_id": snapshot.source,
                "snapshot_id": snapshot.snapshot,
                "schema_status": compatibility.status,
            },
        )

    def forbid(
        self,
        board: engine.Board,
        manifest: provenance.Manifest,
    ) -> None:
        """Rejects resuming trials computed on different data.

        Args:
            board: The run's board, holding the checkpoints.
            manifest: The identity of the data just read.

        Raises:
            ConfigError: If the run has checkpoints and the data hash differs
                from the one recorded when they were computed.
        """
        if board.services.store is None or not board.services.checkpoints:
            return
        saved = board.services.store.path("dataset_manifest.json")
        if not saved.exists():
            return
        previous = provenance.Manifest.decode(
            json.loads(saved.read_text(encoding="utf-8"))
        ).digests["data"]
        current = manifest.digests["data"]
        if previous != current:
            logger.debug("the data changed since the checkpoints were made")
            raise errors.ConfigError(
                "cannot resume: the data changed since the checkpointed "
                "trials were computed",
                {"saved": previous, "current": current},
            )
