"""Observers that turn supported Python data into catalog evidence."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
import logging
from typing import Any
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.data.catalog import canon
from scmle.data.catalog import evidence
from scmle.data.catalog import identity

logger = logging.getLogger(__name__)

MATRIX_DIMENSIONS = 2


Shaped = tuple[pandas.DataFrame | None, str, tuple[int, ...]]
"""An observation frame (or None), the detected data form and its shape."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Intake:
    """Caller-owned data on its way to a bounded observation frame.

    Attributes:
        data: The object to convert.
    """

    data: Any

    def sequential(self) -> bool:
        """Returns whether the data can represent an ordered column.

        Returns:
            True for sequences and NumPy arrays other than strings, bytes,
            byte arrays, and mappings.
        """
        return isinstance(
            self.data, (Sequence, numpy.ndarray)
        ) and not isinstance(self.data, (str, bytes, bytearray, Mapping))

    def adopt(self) -> Shaped:
        """Converts a pandas DataFrame or Series to an observation frame.

        Returns:
            A tuple ``(frame, kind, shape)``; a Series becomes a one-column
            frame named after the Series, or ``value`` when it has no name.
        """
        data = self.data
        if isinstance(data, pandas.DataFrame):
            return data, "pandas_dataframe", Frame(frame=data).measure()
        name = str(data.name) if data.name is not None else "value"
        frame = data.to_frame(name=name)
        return frame, "pandas_series", Frame(frame=frame).measure()

    def tabulate(self) -> Shaped:
        """Converts a NumPy array to an observation frame.

        Returns:
            A tuple ``(frame, kind, shape)``; the frame is None for an array
            with more than two dimensions.
        """
        data = self.data
        if data.ndim == 0:
            frame = pandas.DataFrame({"value": [data.item()]})
            return frame, "numpy_scalar", ()
        shape = tuple(int(value) for value in data.shape)
        if data.ndim == 1:
            frame = pandas.DataFrame({"value": data})
            return frame, "numpy_array", shape
        if data.ndim == MATRIX_DIMENSIONS:
            frame = pandas.DataFrame(
                data, columns=[str(value) for value in range(data.shape[1])]
            )
            return frame, "numpy_array", shape
        return None, "numpy_array", shape

    def assemble(self) -> Shaped:
        """Converts a mapping of columns, or a single record, to a frame.

        Returns:
            A tuple ``(frame, kind, shape)``; a mapping whose values are all
            sequences is a set of columns, any other mapping is one record.

        Raises:
            InputError: If a mapping of columns has columns of unequal length.
        """
        values = list(self.data.values())
        if values and all(Intake(data=value).sequential() for value in values):
            lengths = {len(value) for value in values}
            if len(lengths) != 1:
                logger.debug("mapping columns have %d lengths", len(lengths))
                raise errors.InputError(
                    "mapping columns must have equal lengths"
                )
            frame = pandas.DataFrame(self.data)
            return frame, "column_mapping", Frame(frame=frame).measure()
        frame = pandas.DataFrame([dict(self.data)])
        return frame, "record_mapping", Frame(frame=frame).measure()

    def coerce(self) -> Shaped:
        """Converts supported record-shaped data to a bounded frame.

        Returns:
            A tuple ``(frame, kind, shape)``. ``frame`` is a DataFrame, or
            None for byte payloads, NumPy arrays with more than two
            dimensions, and opaque objects. ``kind`` names the detected form
            (the type name for opaque objects). ``shape`` is the dimensions
            of the data, ``()`` for scalars and opaque objects.

        Raises:
            InputError: If a mapping of columns has columns of unequal length.
        """
        data = self.data
        if isinstance(data, (pandas.DataFrame, pandas.Series)):
            return self.adopt()
        if isinstance(data, numpy.ndarray):
            return self.tabulate()
        if isinstance(data, Mapping):
            return self.assemble()
        if isinstance(data, (list, tuple)):
            if data and all(isinstance(value, Mapping) for value in data):
                frame = pandas.DataFrame.from_records(data)
                return frame, "record_sequence", Frame(frame=frame).measure()
            frame = pandas.DataFrame({"value": list(data)})
            return frame, "sequence", Frame(frame=frame).measure()
        return self.fallback()

    def fallback(self) -> Shaped:
        """Describes bytes, scalars and opaque objects.

        Returns:
            A tuple ``(frame, kind, shape)``; the frame is None for bytes and
            opaque objects, whose kind is the type name.
        """
        data = self.data
        if isinstance(data, (bytes, bytearray, memoryview)):
            return None, "bytes", (len(data),)
        if (
            isinstance(data, (str, int, float, bool, datetime.date))
            or data is None
        ):
            frame = pandas.DataFrame({"value": [data]})
            return frame, "scalar", ()
        return None, type(data).__name__, ()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Frame:
    """An observation frame and the evidence read from it.

    Attributes:
        frame: The frame to inspect; it is never modified.
    """

    frame: pandas.DataFrame

    def measure(self) -> tuple[int, ...]:
        """Reads the dimensions of the frame as plain integers.

        Returns:
            The frame's shape.
        """
        return tuple(int(value) for value in self.frame.shape)

    def describe(self) -> tuple[evidence.Field, ...]:
        """Returns ordered field metadata, keeping duplicate column positions.

        Returns:
            One field per column, in column order, with the dtype as a string.
        """
        return tuple(
            evidence.Field(name=str(name), kind=str(kind))
            for name, kind in zip(
                self.frame.columns, self.frame.dtypes.astype(str), strict=True
            )
        )

    def tally(self) -> evidence.Missingness:
        """Measures missingness without imputing or modifying the frame.

        Returns:
            An observed summary. Per-field counts are keyed by column name,
            with ``name[position]`` used for names that occur more than once.
        """
        frame = self.frame
        missing = frame.isna()
        counts = missing.sum(axis=0)
        names = [str(name) for name in frame.columns]
        fields = {
            (name if names.count(name) == 1 else f"{name}[{position}]"): int(
                count
            )
            for position, (name, count) in enumerate(
                zip(names, counts, strict=True)
            )
        }
        return evidence.Missingness(
            status="observed",
            total=int(frame.shape[0] * frame.shape[1]),
            missing=int(counts.sum()),
            incomplete=int(missing.any(axis=1).sum()),
            fields=fields,
        )

    def dedupe(self) -> evidence.Duplication:
        """Measures duplicate rows and keeps unsupported cases as evidence.

        Returns:
            A summary counting every row that has at least one identical row
            (all copies, not only the repeats). If row equality is not
            supported for some field, a ``not_observed`` summary with zero
            duplicates.
        """
        frame = self.frame
        try:
            mask = frame.duplicated(keep=False)
        except (TypeError, ValueError):
            # handled: returned as not_observed summary; documented
            logger.debug("row equality is not supported for this frame")
            return evidence.Duplication(
                status="not_observed",
                rows=0,
                fraction=0.0,
                method="row equality was not supported for one or more fields",
            )
        rows = int(mask.sum())
        fraction = rows / len(frame) if len(frame) else 0.0
        return evidence.Duplication(
            status="observed",
            rows=rows,
            fraction=fraction,
            method="pandas.DataFrame.duplicated(keep=False)",
        )

    @staticmethod
    def unobserved(
        status: str, field: str | None, limitation: str, blocker: str
    ) -> tuple[evidence.Labeling, tuple[str, ...], tuple[str, ...]]:
        """The summary of a label that could not be read, with its reasons.

        Args:
            status: ``not_declared`` or ``not_observed``.
            field: The declared label column, or None.
            limitation: The limitation it records.
            blocker: The blocker it records.

        Returns:
            The empty summary, the limitation and the blocker.
        """
        return (
            evidence.Labeling(
                status=status,
                field=field,
                observed=0,
                missing=0,
                distinct=0,
                distribution={},
            ),
            (limitation,),
            (blocker,),
        )

    def summarize(
        self, label: str | None
    ) -> tuple[evidence.Labeling, tuple[str, ...], tuple[str, ...]]:
        """Summarizes only an explicitly named label column.

        Args:
            label: Name of the declared label column, or None.

        Returns:
            A tuple ``(summary, limitations, blockers)``. The summary is
            ``not_declared`` without a label column, ``not_observed`` when the
            column is absent or appears more than once, and otherwise
            ``missing_all``, ``constant``, or ``observed`` with a distribution
            keyed by canonical JSON of each value.
        """
        frame = self.frame
        if label is None:
            return self.unobserved(
                "not_declared",
                None,
                "label_was_not_declared",
                "label_contract_not_declared_for_supervised_use",
            )
        if label not in frame.columns:
            return self.unobserved(
                "not_observed",
                label,
                "declared_label_could_not_be_observed",
                "declared_label_field_is_not_available",
            )
        if list(frame.columns).count(label) != 1:
            return self.unobserved(
                "not_observed",
                label,
                "declared_label_field_is_ambiguous",
                "declared_label_field_is_ambiguous",
            )
        series = frame[label]
        missing = int(series.isna().sum())
        observed = series[~series.isna()]
        distribution: dict[str, int] = {}
        for value in observed.tolist():
            bucket = canon.Canon(
                value=canon.Canon(value=value).canonicalize()
            ).canonize()
            distribution[bucket] = distribution.get(bucket, 0) + 1
        count = len(observed)
        distinct = len(distribution)
        status = (
            "missing_all"
            if not count
            else ("constant" if distinct == 1 else "observed")
        )
        return (
            evidence.Labeling(
                status=status,
                field=label,
                observed=count,
                missing=missing,
                distinct=distinct,
                distribution=distribution,
            ),
            (),
            ("label_is_constant",) if status == "constant" else (),
        )

    def extract(self, kind: str, shape: tuple[int, ...]) -> dict[str, Any]:
        """Returns canonical content for a frame-backed observation.

        Args:
            kind: Name of the detected data form.
            shape: Dimensions of the original data.

        Returns:
            A JSON-native dictionary of the kind, shape, schema, and all rows
            in order, with each value canonicalized.
        """
        rows = [
            [canon.Canon(value=value).canonicalize() for value in row]
            for row in self.frame.itertuples(index=False, name=None)
        ]
        return {
            "data_kind": kind,
            "shape": list(shape),
            "schema": [field.encode() for field in self.describe()],
            "rows": rows,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """Intermediate evidence produced by the supported data observers.

    Attributes:
        kind: Name of the detected data form.
        shape: Dimensions of the data.
        schema: Ordered fields of the observed schema.
        samples: Number of samples observed.
        missingness: Observed missing-value summary.
        duplicates: Observed duplicate-row summary.
        label: Label summary.
        identity: SHA-256 digest of the content.
        limitations: What the evidence does not establish.
        blockers: Conditions that block release.
    """

    kind: str
    shape: tuple[int, ...]
    schema: tuple[evidence.Field, ...]
    samples: int
    missingness: evidence.Missingness
    duplicates: evidence.Duplication
    label: evidence.Labeling
    identity: str
    limitations: tuple[str, ...]
    blockers: tuple[str, ...]

    @classmethod
    def scrutinize(
        cls,
        frame: pandas.DataFrame,
        kind: str,
        shape: tuple[int, ...],
        label: str | None,
        claimed: str | None,
    ) -> Self:
        """Observes frame-backed data: schema, quality, label and identity.

        Args:
            frame: The observation frame.
            kind: Name of the detected data form.
            shape: Dimensions of the original data.
            label: Name of the declared label column, or None.
            claimed: Caller-supplied SHA-256 digest of the content, or None
                to digest the canonical frame content.

        Returns:
            The observation, with missing values and duplicate rows reported
            as limitations and release blockers, not repaired.
        """
        limitations: list[str] = []
        blockers: list[str] = []
        held = Frame(frame=frame)
        missingness = held.tally()
        duplicates = held.dedupe()
        labeling, noted, blocked = held.summarize(label)
        limitations.extend(noted)
        blockers.extend(blocked)
        if missingness.missing:
            limitations.append("missing_values_are_reported_not_repaired")
            blockers.append("missingness_policy_not_declared")
        if duplicates.rows:
            limitations.append("duplicate_rows_are_reported_not_removed")
            blockers.append("duplicate_policy_not_declared")
        if claimed is None:
            content = canon.Canon(value=held.extract(kind, shape)).fingerprint()
        else:
            content = identity.Digest(
                value=claimed, name="content_identity"
            ).assay()
            limitations.append("content_identity_was_supplied_by_caller")
        return cls(
            kind=kind,
            shape=shape,
            schema=held.describe(),
            samples=int(frame.shape[0]),
            missingness=missingness,
            duplicates=duplicates,
            label=labeling,
            identity=content,
            limitations=tuple(dict.fromkeys(limitations)),
            blockers=tuple(dict.fromkeys(blockers)),
        )

    @classmethod
    def weigh(
        cls,
        data: bytes | bytearray | memoryview,
        kind: str,
        shape: tuple[int, ...],
        label: str | None,
        claimed: str | None,
    ) -> Self:
        """Observes a byte payload without decoding it.

        Args:
            data: The payload.
            kind: Name of the detected data form.
            shape: Dimensions of the payload.
            label: Name of the declared label column, or None.
            claimed: Caller-supplied SHA-256 digest of the content, or None
                to digest the bytes.

        Returns:
            The observation: one payload field, one sample, and no
            missingness, duplicate or label evidence.
        """
        limitations: list[str] = []
        blockers: list[str] = []
        content = (
            f"sha256:{hashlib.sha256(bytes(data)).hexdigest()}"
            if claimed is None
            else identity.Digest(value=claimed, name="content_identity").assay()
        )
        if claimed is not None:
            limitations.append("content_identity_was_supplied_by_caller")
        limitations.append("modality_specific_decoding_was_not_attempted")
        labeling, noted, blocked = Frame(frame=pandas.DataFrame()).summarize(
            label
        )
        limitations.extend(noted)
        blockers.extend(blocked)
        blockers.append("modality_specific_decoder_not_declared")
        return cls(
            kind=kind,
            shape=shape,
            schema=(evidence.Field(name="payload", kind="bytes"),),
            samples=1,
            missingness=evidence.Missingness(
                status="not_observed",
                total=0,
                missing=0,
                incomplete=0,
                fields={},
            ),
            duplicates=evidence.Duplication(
                status="not_observed",
                rows=0,
                fraction=0.0,
                method="raw bytes have no row identity",
            ),
            label=labeling,
            identity=content,
            limitations=tuple(limitations),
            blockers=tuple(blockers),
        )

    @classmethod
    def examine(
        cls,
        data: Any,
        label: str | None,
        claimed: str | None,
    ) -> Self:
        """Observes a supported object and produces quality evidence.

        Args:
            data: The object to observe.
            label: Name of the declared label column, or None.
            claimed: Caller-supplied SHA-256 digest of the content, or None
                to compute one when the content is observable.

        Returns:
            The observation. Frame-backed data gets schema, missingness,
            duplicate, and label evidence; bytes get a single payload field;
            opaque objects get only the supplied identity and a single-sample
            placeholder.

        Raises:
            KindError: If the object is opaque (neither frame-backed nor
                bytes) and no ``claimed`` identity is given.
        """
        frame, kind, shape = Intake(data=data).coerce()
        logger.debug("observing %s data of shape %s", kind, shape)
        if frame is not None:
            return cls.scrutinize(frame, kind, shape, label, claimed)
        if isinstance(data, (bytes, bytearray, memoryview)):
            return cls.weigh(data, kind, shape, label, claimed)
        if claimed is None:
            logger.debug("opaque %s data has no supplied identity", kind)
            raise errors.KindError(
                "opaque data needs a caller-supplied SHA-256 content_identity"
            )
        content = identity.Digest(
            value=claimed, name="content_identity"
        ).assay()
        labeling, noted, blocked = Frame(frame=pandas.DataFrame()).summarize(
            label
        )
        return cls(
            kind=kind,
            shape=shape,
            schema=(evidence.Field(name="value", kind=type(data).__name__),),
            samples=1,
            missingness=evidence.Missingness(
                status="not_observed",
                total=0,
                missing=0,
                incomplete=0,
                fields={},
            ),
            duplicates=evidence.Duplication(
                status="not_observed",
                rows=0,
                fraction=0.0,
                method="opaque object has no row identity",
            ),
            label=labeling,
            identity=content,
            limitations=(
                "schema_and_quality_metrics_were_not_observed",
                "content_identity_was_supplied_by_caller",
                *noted,
            ),
            blockers=("schema_adapter_not_declared", *blocked),
        )
