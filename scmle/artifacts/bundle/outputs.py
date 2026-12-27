"""Scoring reports, exports, the scored history and novelty flags."""

import logging
import pathlib
from typing import Any

import numpy
import pandas

from scmle.artifacts.bundle import core
from scmle.contracts import errors
from scmle.inference import export
import scmle.inference.mapping

logger = logging.getLogger(__name__)


class Outputs(core.Core):
    """Scored reports, exports, the history scored rows feed, novelty."""

    def score(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        mapping: scmle.inference.mapping.Mapper | None = None,
    ) -> dict[str, Any]:
        """Predicts and reports the schema diagnostics in one structured result.

        Required columns that are missing or malformed raise `SchemaError`.
        The rows are prepared once and every output reads that one frame. A
        model whose labels are its most probable class (`Core.argmax`) runs
        once: the labels are read from the probabilities, so a served
        request makes one model pass, not two (C7, `plan/claims/c7.md`).

        Args:
            data: DataFrame or path to a supported tabular dataset.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            A dict with `predictions`, `model_version`, `schema_valid` and
            `diagnostics` (ignored columns, missing-value counts, unseen
            categories). Classifiers also get `classes` and `probabilities`,
            and a bundle with a novelty detector gets `out_of_distribution`.
        """
        frame = self.read(data)
        if mapping is not None:
            frame = mapping.apply(frame, [*self.features, self.schema.target])
        report = self.validate(frame)
        prepared = self.prepare(frame)
        probabilities = (
            None
            if self.schema.classes is None
            else self.probabilities(prepared)
        )
        predictions = self.labels(prepared, probabilities)
        result: dict[str, Any] = {
            "predictions": numpy.asarray(predictions).tolist(),
            "model_version": self.info.version,
            "schema_valid": report.valid,
            "diagnostics": {
                "ignored_columns": list(report.extra),
                "missing_values": report.gaps,
                "unseen_categories": report.unseen,
            },
        }
        if self.schema.classes is not None and probabilities is not None:
            result["classes"] = list(self.schema.classes)
            result["probabilities"] = probabilities.tolist()
        if self.novelty is not None:
            result["out_of_distribution"] = self.novelty.score(prepared)[
                "out_of_distribution"
            ].tolist()
        return result

    def pin(self, path: str | pathlib.Path | None = None) -> str:
        """Returns the build environment as pinned requirements.

        Args:
            path: Where to write it; omit to only return the text.

        Returns:
            Comment lines with the Python version, platform and framework
            version, then every distribution installed when the model was
            built as `name==version`, ready for `pip install -r`.
        """
        text = self.info.lock()
        if path is not None:
            pathlib.Path(path).write_text(text, encoding="utf-8", newline="\n")
        return text

    def export(
        self,
        path: str | pathlib.Path,
        check: pandas.DataFrame | None = None,
        tolerance: float = export.DEFAULT_TOLERANCE,
        unverified: bool = False,
    ) -> pathlib.Path:
        """Writes the pipeline as an ONNX graph (`onnx` extra), verified.

        Verification is the default: the graph and the pipeline score
        `check`, rows held out from training, and the export is blocked
        when they diverge (`export.Gate.verify`). Too few held-out rows
        are refused before the converter is imported or run. A blocked
        graph is removed. `<path>.manifest.json` records the graph's
        digest and the check's result, or that the check was skipped.

        Args:
            path: Destination file.
            check: At least `export.ROWS` held-out rows to score with
                both the graph and the pipeline.
            tolerance: Largest allowed probability / scaled value difference;
                a larger value is the gate's override.
            unverified: Skip the check (the manifest says so); `check` must
                then be None.

        Returns:
            The path written.

        Raises:
            ArtifactError: For models that cannot be exported faithfully
                (only binary or multiclass classification and regression
                are supported), an attached probability calibrator, or a
                missing `onnx` extra.
            BlockedError: When the check fails: fewer than
                `export.ROWS` rows (none given included), or a
                divergence beyond `tolerance`.
            ConfigError: When `check` is given with `unverified`.
        """
        if unverified and check is not None:
            raise errors.ConfigError(
                "pass held-out rows to check, or unverified, not both"
            )
        if not unverified:
            export.Gate.enough(check)
        written = export.Exporter(self).export(path)
        gate = export.Gate(self)
        report = None
        if not unverified:
            try:
                report = gate.verify(written, check, tolerance)
            except errors.BlockedError:
                written.unlink(missing_ok=True)
                raise
        gate.record(written, report, tolerance)
        return written

    def remember(self, data: str | pathlib.Path | pandas.DataFrame) -> None:
        """Adds scored rows to the history later records will look back on.

        Call this after scoring when the rows are real, ordered observations
        (as the serving adapters do). Rows with the same entity and time as
        stored ones replace them. Nothing happens for models without series
        features.

        Args:
            data: The rows that were scored.
        """
        if not self.schema.series:
            return
        with self.lock:  # Read-modify-write of `history`.
            builder = self.assemble()
            frame = self.read(data)
            columns = builder.historical
            parts = [frame[columns]]
            if self.history is not None:
                parts.insert(0, self.history)
            combined = pandas.concat(parts, ignore_index=True)
            key = [c for c in (self.schema.group, self.schema.time) if c]
            combined = combined.drop_duplicates(subset=key, keep="last")
            self.history = builder.retain(combined)

    def atypical(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        mapping: scmle.inference.mapping.Mapper | None = None,
    ) -> pandas.DataFrame:
        """Flags rows that look unlike the training data.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            A frame with `novelty_score`, `out_of_range_features` and
            `out_of_distribution` per row.

        Raises:
            ArtifactError: If the bundle has no novelty detector.
        """
        if self.novelty is None:
            raise errors.ArtifactError("this bundle has no novelty detector")
        frame = self.prepare(data, mapping)
        return self.novelty.score(frame)
