"""Checkpoint and deterministic-output contracts for tabular JEPA."""

import importlib.util
import json

import numpy
import pytest

from scmle import envelope
from scmle.contracts import errors
from scmle.models.deeplearning.jepa import Embedder

KEY = "checkpoint-test-key"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch is not installed",
)


class TestJepaCheckpoint:
    """The jepa checkpoint tests."""

    @staticmethod
    def features() -> numpy.ndarray:
        """Return a small finite numeric table with repeatable values."""
        rng = numpy.random.default_rng(17)
        return rng.normal(size=(32, 5)).astype(numpy.float32)

    @staticmethod
    def estimator() -> Embedder:
        """Return a short-running JEPA configuration for contract tests."""
        return Embedder(
            hidden_size=12,
            embedding_size=6,
            epochs=3,
            batch_size=16,
            random_state=23,
        )

    def test_checkpoint_round_trip_preserves_embeddings(self, tmp_path):
        """A saved representation reloads without retraining or torch state."""
        rows = self.features()
        original = self.estimator().fit(rows)
        before = original.transform(rows[:7])
        checkpoint = original.stash(tmp_path / "jepa.bin", KEY)
        restored = Embedder.restore(checkpoint, KEY)
        numpy.testing.assert_allclose(restored.transform(rows[:7]), before)
        assert restored.training_report_ == original.training_report_

    def test_an_unsigned_checkpoint_needs_trust(self, tmp_path, monkeypatch):
        """SEC-1: nothing is unpickled from a checkpoint nobody signed."""
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        checkpoint = (
            self.estimator().fit(self.features()).stash(tmp_path / "j.bin")
        )
        with pytest.raises(errors.ArtifactError, match="not signed"):
            Embedder.restore(checkpoint, KEY)
        assert Embedder.restore(checkpoint, trusted=True)

    def test_same_seed_reproduces_training_and_transform_output(self):
        """The declared random state makes repeated CPU fits reproducible."""
        rows = self.features()
        first = self.estimator().fit(rows).transform(rows)
        second = self.estimator().fit(rows).transform(rows)

        numpy.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)

    def test_invalid_checkpoint_format_is_rejected(self, tmp_path):
        """A random joblib payload cannot be treated as a JEPA checkpoint."""
        import joblib

        path = tmp_path / "invalid.joblib"
        joblib.dump({"format": "unknown"}, path)
        with pytest.raises(ValueError, match="not an scmle envelope"):
            Embedder.restore(path, KEY, trusted=True)

    def test_checkpoint_payload_tampering_is_rejected(self, tmp_path):
        """A modified serialized payload fails the integrity check."""
        checkpoint = (
            self.estimator().fit(self.features()).stash(tmp_path / "j.bin", KEY)
        )
        raw = bytearray(checkpoint.read_bytes())
        raw[-1] ^= 1
        checkpoint.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="digest"):
            Embedder.restore(checkpoint, KEY)

    def test_checkpoint_metadata_mismatch_is_rejected(self, tmp_path):
        """Envelope metadata cannot silently describe another representation."""
        checkpoint = (
            self.estimator().fit(self.features()).stash(tmp_path / "j.bin", KEY)
        )
        meta, payload = envelope.Envelope.read(checkpoint, KEY)
        edited = {**meta, "input_width": meta["input_width"] + 1}
        magic, header, body = checkpoint.read_bytes().split(b"\n", 2)
        record = json.loads(header)
        record["meta"] = edited
        checkpoint.write_bytes(
            magic + b"\n" + json.dumps(record).encode() + b"\n" + body
        )
        with pytest.raises(errors.ArtifactError, match="not authentic"):
            Embedder.restore(checkpoint, KEY)
        envelope.Envelope(meta=edited, payload=payload).seal(checkpoint, KEY)
        with pytest.raises(ValueError, match="metadata does not match"):
            Embedder.restore(checkpoint, KEY)
