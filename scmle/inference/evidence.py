"""Content-linked inference evidence for completed model runs."""

from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import lineage
from scmle.contracts import records

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Link:
    """Identity of one inference event linked to an exact model bundle.

    Attributes:
        event: Unique identifier of the inference event.
        payload: Fingerprint of the request input.
        prediction: Fingerprint of the produced output.
        bundle: Digest of the model bundle that served the event.
        timestamp: ISO 8601 time of the event, including a timezone.
        graph: Digest of the evidence graph after the event was added.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "digests": {
                "payload": "payload",
                "prediction": "prediction",
                "bundle": "bundle",
                "graph": "graph",
            }
        },
    )

    event: str
    payload: str
    prediction: str
    bundle: str
    timestamp: str
    graph: str

    def __post_init__(self) -> None:
        """Validates the identity fields and the timestamp.

        Raises:
            InputError: If a field is not a non-blank string, the timestamp
                is not ISO 8601, or the timestamp has no timezone.
        """
        for name in (
            "event",
            "payload",
            "prediction",
            "bundle",
            "timestamp",
            "graph",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                logger.debug("refusing a link whose %s is empty", name)
                raise errors.InputError(f"{name} must not be empty")
        parsed = datetime.datetime.fromisoformat(self.timestamp)
        if parsed.tzinfo is None:
            logger.debug("refusing a link timestamp without a timezone")
            raise errors.InputError("timestamp must include a timezone")

    def encode(self) -> dict[str, str]:
        """Converts the link to a JSON-native record.

        Returns:
            The event and timestamp, and the four digests under `digests`.
        """
        return self.spelling.write(dataclasses.asdict(self))

    def node(self) -> lineage.Node:
        """Builds the inference node of the event.

        Returns:
            A node `inference:<event>` whose attributes are the identity
            fields (without the graph digest) under their stored names and
            whose digest is the SHA-256 of their canonical JSON.
        """
        attributes = {
            "event": self.event,
            "payload": self.payload,
            "prediction": self.prediction,
            "bundle": self.bundle,
            "timestamp": self.timestamp,
        }
        digest = hashlib.sha256(
            json.dumps(
                attributes,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return lineage.Node(
            identifier=f"inference:{self.event}",
            kind=lineage.Kind.INFERENCE,
            digest=digest,
            attributes=dict(attributes),
        )


class Linker:
    """Appends exact-bundle inference nodes to a durable evidence graph."""

    def __init__(self, path: str | pathlib.Path) -> None:
        """Binds the linker to a graph file.

        Args:
            path: Path of the evidence graph JSON file.
        """
        self.path = pathlib.Path(path)

    def link(
        self,
        *,
        event: str,
        payload: str,
        prediction: str,
        bundle: str,
        timestamp: str,
    ) -> Link:
        """Links an inference event and atomically persists the graph.

        The caller supplies fingerprints from the serving boundary. The
        linker never infers identity from prediction values or mutable logs.
        Repeating the exact event leaves the graph content unchanged (the
        file is still rewritten); reusing an event ID with any changed field
        is rejected.

        Args:
            event: Unique identifier of the inference event.
            payload: Fingerprint of the request input.
            prediction: Fingerprint of the produced output.
            bundle: Digest of the model bundle; it must equal the digest of
                the graph's `bundle` node.
            timestamp: ISO 8601 time of the event, including a timezone.

        Returns:
            The link, carrying the digest of the graph after the event was
            added.

        Raises:
            InputError: If an identity field is blank, the timestamp is
                invalid or lacks a timezone, the graph has no bundle node,
                `bundle` does not match the graph's bundle, the event ID is
                already used with a different identity, or the graph file
                fails the checks of `load`.
        """
        candidate = Link(
            event=event,
            payload=payload,
            prediction=prediction,
            bundle=bundle,
            timestamp=timestamp,
            graph="pending",
        )
        graph = self.load()
        served = graph.nodes.get("bundle")
        if served is None or served.kind is not lineage.Kind.BUNDLE:
            logger.debug("refusing a link: the graph has no bundle node")
            raise errors.InputError("evidence graph has no bundle node")
        if served.digest != bundle:
            logger.debug("refusing a link: the bundle digest differs")
            raise errors.InputError(
                "inference bundle digest does not match graph"
            )
        node = candidate.node()
        graph.add(node)
        graph.connect(
            lineage.Edge(
                source="bundle", target=node.identifier, relationship="serves"
            )
        )
        record = graph.encode()
        record["graph_digest"] = graph.digest()
        self.write(record)
        logger.info("linked an inference event to the evidence graph")
        return dataclasses.replace(candidate, graph=str(record["graph_digest"]))

    def load(self) -> lineage.Graph:
        """Loads and validates the persisted evidence graph.

        Returns:
            The graph rebuilt from the file.

        Raises:
            KindError: If the file does not hold a JSON object.
            InputError: If the stored `graph_digest` does not match the
                content. A file without `graph_digest` is accepted.
        """
        record = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(record, Mapping):
            logger.debug("refusing an evidence graph that is not an object")
            raise errors.KindError("evidence graph must be a JSON object")
        graph = lineage.Graph.decode(record)
        stored = record.get("graph_digest")
        if stored is not None and stored != graph.digest():
            logger.debug("refusing an evidence graph whose digest differs")
            raise errors.InputError(
                "evidence graph digest does not match content"
            )
        return graph

    def write(self, record: dict[str, Any]) -> None:
        """Persists graph JSON atomically, with flushed directory metadata.

        Args:
            record: JSON-serializable graph record; missing parent
                directories of the file are created.
        """
        content = json.dumps(record, ensure_ascii=False, sort_keys=True)
        durability.disk.write(self.path, (content + "\n").encode("utf-8"))
