"""Prediction and outcome events with delayed-label handling.

Predictions are logged when served; outcomes arrive later (or never) and are
joined by event id. Rows without an outcome are carried explicitly as missing
rather than silently dropped, so performance estimates know their coverage.
"""

import dataclasses
import datetime
import hashlib
import itertools
import json
import logging
import operator
import os
import pathlib
import tempfile
import time
from typing import Any
import uuid

import numpy
import pandas

from scmle import durability
import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import observability
from scmle.monitoring import behaviour
import scmle.monitoring.observability

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Served:
    """One served prediction.

    Attributes:
        event_id: Identifier used to attach the outcome later.
        model_version: Version label of the model that predicted.
        timestamp: UTC time of the prediction.
        features: The input feature values.
        prediction: The predicted label or value.
        probability: Positive-class probability for binary models.
    """

    event_id: str
    model_version: str
    timestamp: str
    features: dict[str, Any]
    prediction: Any
    probability: float | None = None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """The true outcome for an earlier prediction.

    Attributes:
        event_id: Identifier of the prediction it belongs to.
        timestamp: UTC time the outcome became known.
        actual: The observed label or value.
    """

    event_id: str
    timestamp: str
    actual: Any


class Telemetry:
    """The redacted observability sidecar beside a prediction log.

    Attributes:
        path: The JSONL prediction log the sidecar sits beside.
        policy: Policy enabling the redacted sidecar, if any.
        run: Serving-run identity used in observability events, if given.
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        *,
        policy: observability.Requirements | None = None,
        run: str | None = None,
    ) -> None:
        """Initializes the log.

        Args:
            path: JSONL file; created on first write.
            policy: Optional policy enabling a redacted
                observability sidecar beside the prediction log.
            run: Stable serving-run identity used in observability events;
                the model version is used when omitted.
        """
        self.path = pathlib.Path(path)
        self.policy = policy
        self.run = run

    @staticmethod
    def moment(line: str) -> datetime.datetime:
        """Reads the timestamp of one observability sidecar line.

        Args:
            line: One JSON line of the sidecar.

        Returns:
            The record's `timestamp`, parsed.

        Raises:
            ValueError: If the record is not a JSON object of type `inference`.
        """
        record = json.loads(line)
        if not isinstance(record, dict):
            logger.debug("sidecar line refused: not a JSON object")
            raise errors.InputError(
                "observability records must be JSON objects"
            )
        if record.get("type") != "inference":
            logger.debug("sidecar line refused: not an inference record")
            raise errors.InputError(
                "observability records must have type inference"
            )
        return scmle.monitoring.observability.Evaluation.parse(
            str(record["timestamp"]), "event.timestamp"
        )

    @staticmethod
    def fingerprint(frame: pandas.DataFrame) -> str:
        """Digest of the prepared input rows for the observability sidecar.

        Args:
            frame: The prepared rows.

        Returns:
            The SHA-256 of the row hashes; for rows pandas cannot hash, that of
            their JSON, prefixed ``json:`` so the two schemes never compare.
        """
        scheme = ""
        try:
            payload = (
                pandas.util.hash_pandas_object(frame, index=False)
                .to_numpy(dtype="uint64")
                .tobytes()
            )
        except (TypeError, ValueError):
            # handled: the fallback scheme is named in the fingerprint, so a
            # JSON fingerprint is never compared with a row-hash one
            scheme = "json:"
            payload = frame.to_json(
                orient="split", date_format="iso", default_handler=str
            ).encode("utf-8")
        return scheme + hashlib.sha256(payload).hexdigest()

    @property
    def sidecar(self) -> pathlib.Path:
        """The path of the redacted sidecar, next to the prediction log."""
        return self.path.with_suffix(".observability.jsonl")

    def log(
        self,
        bundle: scmle.artifacts.bundle.Bundle,
        request: str,
        started: float,
        outcome: str,
        *,
        digest: str | None,
        category: str | None = None,
    ) -> None:
        """Writes one redacted inference event when telemetry is enabled.

        Args:
            bundle: Serving model.
            request: Identifier of the request.
            started: `time.perf_counter()` reading when the request began.
            outcome: `success` or `error`.
            digest: Digest of the input rows, or None.
            category: Name of the error type for a failure.
        """
        if self.policy is None:
            return
        model = bundle.info.files.get(
            scmle.artifacts.bundle.MODEL_FILE, bundle.info.version
        )
        event = observability.Inference(
            request=request,
            run=self.run or bundle.info.version,
            model_fingerprint=model,
            outcome=outcome,
            latency=(time.perf_counter() - started) * 1000.0,
            timestamp=events.Event.stamp(),
            fingerprint=digest,
            category=category,
            fields=self.policy.fields,
        )
        durability.disk.append(
            self.sidecar,
            json.dumps(
                {"type": "inference", **event.encode()},
                ensure_ascii=True,
                separators=(",", ":"),
            )
            + "\n",
        )

    def purge(self, observed_at: str | None = None) -> dict[str, Any]:
        """Atomically remove redacted events older than the policy window.

        The raw prediction log is intentionally untouched. Retention applies
        only to the redacted observability sidecar, and malformed evidence
        aborts before replacement so an operator never receives a silently
        truncated log. Appends to the sidecar wait while the rewrite runs, so
        none is lost to the replaced file.

        Args:
            observed_at: Evaluation time as an ISO-8601 timestamp with timezone;
                the current time if None.

        Returns:
            The evaluation time, the cutoff and the number of events retained
            and removed.
        """
        with durability.disk.latch(self.sidecar):
            return self.prune(observed_at)

    def prune(self, observed_at: str | None) -> dict[str, Any]:
        """Rewrites the sidecar while holding its lock.

        Args:
            observed_at: Evaluation time as an ISO-8601 timestamp with timezone;
                the current time if None.

        Returns:
            The evaluation time, the cutoff and the number of events retained
            and removed (0 and 0 if there is no sidecar).

        Raises:
            ValueError: If no observability policy is set, or a sidecar record
                is not a JSON object of type `inference`.
        """
        if self.policy is None:
            raise errors.InputError(
                "retention enforcement requires an observability policy"
            )
        observed_text = observed_at or events.Event.stamp()
        observed_timestamp = scmle.monitoring.observability.Evaluation.parse(
            observed_text, "observed_at"
        )
        cutoff = observed_timestamp - datetime.timedelta(
            days=self.policy.retention
        )
        path = self.sidecar
        if not path.exists():
            return {
                "observed_at": observed_text,
                "cutoff": cutoff.isoformat(),
                "retained": 0,
                "removed": 0,
            }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent
        )
        retained = 0
        removed = 0
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                with path.open(encoding="utf-8") as source:
                    for line in source:
                        timestamp = self.moment(line)
                        if timestamp < cutoff:
                            removed += 1
                            continue
                        handle.write(line)
                        retained += 1
                handle.flush()
                os.fsync(handle.fileno())
            pathlib.Path(temporary_name).replace(path)
            durability.disk.flush(path.parent)
        except BaseException:
            pathlib.Path(temporary_name).unlink(missing_ok=True)
            raise
        return {
            "observed_at": observed_text,
            "cutoff": cutoff.isoformat(),
            "retained": retained,
            "removed": removed,
        }


class Journal(Telemetry):
    """Append-only JSONL log of predictions and outcomes.

    The redacted sidecar and its retention come from `Telemetry`.
    """

    @staticmethod
    def unwrap(value: Any) -> Any:
        """Converts numpy scalars to plain Python values.

        Args:
            value: Any value.

        Returns:
            `value.item()` if it has one, otherwise the value unchanged.
        """
        return value.item() if hasattr(value, "item") else value

    def append(self, kind: str, record: dict[str, Any]) -> None:
        """Appends one typed record.

        Args:
            kind: Record type, stored as `type`.
            record: Fields of the record.
        """
        line = json.dumps({"type": kind, **record}, default=str)
        durability.disk.append(self.path, line + "\n")

    def chronicle(
        self,
        bundle: scmle.artifacts.bundle.Bundle,
        data: pandas.DataFrame,
        event_ids: list[str] | None = None,
    ) -> list[Served]:
        """Predicts with a bundle and logs every row.

        When an observability policy is set, a redacted inference event is
        written per request, and a failure is logged as an `error` event before
        it propagates.

        Args:
            bundle: Serving model.
            data: Rows to predict.
            event_ids: Optional caller-supplied ids (default: fresh UUIDs).

        Returns:
            The logged events, in row order.

        Raises:
            ValueError: If `event_ids` does not have one id per input row.
        """
        started = time.perf_counter()
        if event_ids is not None and len(event_ids) != len(data):
            raise errors.InputError("event_ids must have one id per input row")
        ids = event_ids or list(
            map(
                operator.call,
                itertools.repeat(lambda: uuid.uuid4().hex, len(data)),
            )
        )
        try:
            frame = bundle.prepare(data)
            predictions = bundle.predict(data)
            scored = behaviour.Behaviour.of(bundle.schema.task).score(
                bundle, data
            )
            probabilities: list[float | None] = (
                [None] * len(frame)
                if scored is None
                else [float(p) for p in scored]
            )
        except Exception as error:
            self.log(
                bundle,
                ids[0] if ids else uuid.uuid4().hex,
                started,
                "error",
                digest=None,
                category=type(error).__name__,
            )
            raise
        digest = self.fingerprint(frame)
        for identifier in ids:
            self.log(bundle, identifier, started, "success", digest=digest)
        logged = []
        for row, event_id in enumerate(ids):
            event = Served(
                event_id=event_id,
                model_version=bundle.info.version,
                timestamp=events.Event.stamp(),
                features={
                    str(k): (None if pandas.isna(v) else v)
                    for k, v in frame.iloc[row].to_dict().items()
                },
                prediction=self.unwrap(predictions[row]),
                probability=probabilities[row],
            )
            self.append("prediction", dataclasses.asdict(event))
            logged.append(event)
        return logged

    def record(self, outcomes: dict[str, Any]) -> list[Outcome]:
        """Logs outcomes that became known.

        Args:
            outcomes: Mapping of event id to the observed value.

        Returns:
            The logged events, in the order of the mapping.
        """
        logged = []
        for event_id, actual in outcomes.items():
            event = Outcome(
                event_id=event_id,
                timestamp=events.Event.stamp(),
                actual=self.unwrap(actual),
            )
            self.append("outcome", dataclasses.asdict(event))
            logged.append(event)
        return logged

    def load(self) -> tuple[pandas.DataFrame, pandas.Series, pandas.Series]:
        """Joins predictions with whatever outcomes have arrived.

        Returns:
            Features per prediction, predictions, and outcomes aligned to the
            same index; outcomes are NaN where the label is still missing.
        """
        predictions: dict[str, dict[str, Any]] = {}
        outcomes: dict[str, Any] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record["type"] == "prediction":
                    predictions[record["event_id"]] = record
                else:
                    outcomes[record["event_id"]] = record["actual"]
        ids = list(predictions)
        features = pandas.DataFrame(
            [predictions[i]["features"] for i in ids], index=ids
        )
        predicted = pandas.Series(
            [predictions[i]["prediction"] for i in ids], index=ids
        )
        actual = pandas.Series(
            [outcomes.get(i, numpy.nan) for i in ids], index=ids
        )
        return features, predicted, actual
