"""Reading graph edges from CSV and JSONL records."""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pandas

from scmle.data.modalities.graph.elements import Edge
from scmle.data.modalities.graph.elements import ParseError
from scmle.data.modalities.graph.elements import TemporalError

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Edgelist:
    """The column names an edge file or record set holds its edges under.

    Attributes:
        source: Name of the source column or key.
        target: Name of the target column or key.
        weight: Name of the weight column or key; a missing weight defaults
            to 1.0.
        relation: Name of the relation column or key; a missing or null
            relation becomes ``default``.
        time: Name of the event-time column or key, or None for untimed
            edges. A missing or null value leaves the edge untimed.
    """

    source: str = "source"
    target: str = "target"
    weight: str = "weight"
    relation: str = "relation"
    time: str | None = None

    @staticmethod
    def lines(path: Path) -> Sequence[Mapping[str, Any]]:
        """Reads the objects of a JSONL file, skipping blank lines.

        Args:
            path: The JSONL file.

        Returns:
            One mapping per non-blank line, in file order.

        Raises:
            ParseError: If the file cannot be read, a line is not valid
                JSON, or a line is not an object.
        """
        records: list[dict[str, Any]] = []
        try:
            with path.open(encoding="utf-8") as handle:
                for number, line in enumerate(handle, start=1):
                    content = line.strip()
                    if not content:
                        continue
                    try:
                        record = json.loads(content)
                    except json.JSONDecodeError as error:
                        raise ParseError(
                            f"malformed JSONL at line {number}: {error.msg}"
                        ) from error
                    if not isinstance(record, dict):
                        raise ParseError(
                            f"JSONL line {number} must be an object"
                        )
                    records.append(record)
        except OSError as error:
            logger.debug("failed to read JSONL edges", exc_info=True)
            raise ParseError(f"failed to read JSONL edges: {error}") from error
        return records

    def read(self, path: str | Path) -> tuple[Edge, ...]:
        """Reads CSV or JSONL edge records with bounded schema handling.

        The format is chosen from the file name: ``.csv``, ``.jsonl`` or
        ``.ndjson`` (case-insensitive). Blank JSONL lines are skipped.

        Args:
            path: Edge file.

        Returns:
            The edges in file order.

        Raises:
            ParseError: If the file does not exist, has another extension,
                cannot be read or parsed, a JSONL line is not an object, or a
                record is invalid (see `link`).
        """
        location = Path(path)
        if not location.exists():
            raise ParseError(f"graph edge file not found: {location}")
        suffix = location.name.lower()
        if suffix.endswith(".csv"):
            try:
                # Endpoints are read as written: `007` stays `007` and `NA`
                # or `null` stay node ids, so CSV and JSONL give one graph
                # (MM-7).
                frame = pandas.read_csv(
                    location,
                    converters={self.source: str, self.target: str},
                )
            except (
                OSError,
                pandas.errors.ParserError,
                UnicodeDecodeError,
            ) as error:
                logger.debug("failed to read CSV edges", exc_info=True)
                raise ParseError(
                    f"failed to read CSV edges: {error}"
                ) from error
            records: Sequence[Mapping[str, Any]] = [
                {str(key): value for key, value in record.items()}
                for record in frame.to_dict(orient="records")
            ]
        elif suffix.endswith((".jsonl", ".ndjson")):
            records = self.lines(location)
        else:
            raise ParseError(
                "graph edges must use a .csv, .jsonl, or .ndjson file"
            )
        edges = self.link(records)
        logger.info("read %d graph edges from %s", len(edges), location.name)
        return edges

    def link(self, records: Iterable[Mapping[str, Any]]) -> tuple[Edge, ...]:
        """Converts mappings into immutable edges with deterministic errors.

        Args:
            records: Mappings holding one edge each.

        Returns:
            The edges in record order; identifiers are converted to text.

        Raises:
            ParseError: If a record lacks the source or target key or has a
                null endpoint, a null or non-numeric weight, an invalid event
                time, or values that `Edge` rejects. The message gives the
                1-based record number.
        """
        edges: list[Edge] = []
        for index, record in enumerate(records, start=1):
            if self.source not in record or self.target not in record:
                raise ParseError(
                    f"edge record {index} must contain '{self.source}' and "
                    f"'{self.target}'"
                )
            source = record[self.source]
            target = record[self.target]
            if any(
                pandas.isna(value) or not str(value).strip()
                for value in (source, target)
            ):
                raise ParseError(f"edge record {index} has a missing endpoint")
            given = record.get(self.weight, 1.0)
            if pandas.isna(given):
                raise ParseError(f"edge record {index} has an invalid weight")
            try:
                weight = float(given)
            except (TypeError, ValueError) as error:
                raise ParseError(
                    f"edge record {index} has a non-numeric weight"
                ) from error
            relation = record.get(self.relation, "default")
            if pandas.isna(relation):
                relation = "default"
            moment = None
            stamp = None if self.time is None else record.get(self.time)
            if stamp is not None and not pandas.isna(stamp):
                try:
                    moment = Edge.normalize(stamp)
                except TemporalError as error:
                    raise ParseError(
                        f"edge record {index} has an invalid event time"
                    ) from error
            try:
                edges.append(
                    Edge(
                        source=str(source),
                        target=str(target),
                        weight=weight,
                        relation=str(relation),
                        time=moment,
                    )
                )
            except (TypeError, ValueError) as error:
                raise ParseError(
                    f"invalid edge record {index}: {error}"
                ) from error
        return tuple(edges)
