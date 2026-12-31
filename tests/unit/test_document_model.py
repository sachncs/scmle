"""Tests for the bounded document modelling lifecycle."""

import json
import math
import os

import pytest

from scmle.contracts import errors
from scmle.data.modalities.document import Dataset
from scmle.data.modalities.document import Reader
from scmle.data.modalities.document import Sample
from scmle.models.documents import Classifier
from scmle.models.documents import Config
from scmle.models.documents import Monitor


class TestDocumentModel:
    """The document model tests."""

    @staticmethod
    def sample(document_id: str, content: str, label: str) -> Sample:
        """Build a labelled document fixture."""
        return Sample(identifier=document_id, content=content, label=label)

    @pytest.fixture
    def training_samples(self) -> tuple[Sample, ...]:
        """Return a deterministic binary text-training fixture."""
        return (
            self.sample("train-1", "red apple orchard fruit", "fruit"),
            self.sample("train-2", "red orange orchard harvest", "fruit"),
            self.sample("train-3", "blue ocean water sailing", "water"),
            self.sample("train-4", "blue lake water boat", "water"),
        )

    @pytest.fixture
    def evaluation_samples(self) -> tuple[Sample, ...]:
        """Return held-out documents with both labels represented."""
        return (
            self.sample("test-1", "red fruit harvest", "fruit"),
            self.sample("test-2", "orange orchard", "fruit"),
            self.sample("test-3", "blue water sailing", "water"),
            self.sample("test-4", "lake boat", "water"),
        )

    @staticmethod
    def make_classifier() -> Classifier:
        """Return a bounded configuration suitable for a unit fixture."""
        return Classifier(Config(max_features=32, ngram_range=(1, 1)))

    def test_document_classifier_fits_evaluates_and_explains(
        self,
        training_samples,
        evaluation_samples,
    ):
        """The baseline exposes modelling, evaluation, and explanation evidence."""
        classifier = self.make_classifier().fit(training_samples)

        evaluation = classifier.evaluate(evaluation_samples)
        overview = classifier.overview(count=5)
        spotlight = classifier.spotlight(evaluation_samples[0])
        ablation = classifier.ablate(evaluation_samples[0], count=3, limit=5)

        assert classifier.fitted
        assert set(classifier.predict(evaluation_samples)) == {"fruit", "water"}
        assert len(classifier.predict_proba(evaluation_samples)) == 4
        assert evaluation.samples == 4
        assert evaluation.accuracy >= 0.75
        assert evaluation.macro_f1 >= 0.75
        assert math.isfinite(evaluation.log_loss)
        assert overview.input_hash is None
        assert overview.terms
        assert spotlight.input_hash == evaluation_samples[0].content_hash
        assert spotlight.terms
        assert ablation.method == "term_ablation"
        assert ablation.input_hash == evaluation_samples[0].content_hash
        assert len(ablation.terms) == 3
        assert all(
            math.isfinite(value) and term for term, value in ablation.terms
        )
        assert classifier.digest == classifier.digest

    def test_document_explanations_preserve_source_citations(self):
        """Local explanations carry source identity supplied by the reader."""
        reader = Reader()
        training = (
            reader.load(b"alpha document", identifier="alpha", label="yes"),
            reader.load(b"beta document", identifier="beta", label="no"),
        )
        classifier = self.make_classifier().fit(training)

        explanation = classifier.spotlight(training[0])
        payload = explanation.encode()

        assert explanation.citations
        assert payload["citations"][0]["digests"]["source"] == (
            training[0].digest
        )

    def test_document_term_ablation_rejects_invalid_configuration(
        self,
        training_samples,
    ):
        """Term ablation validates both result and work bounds."""
        classifier = self.make_classifier().fit(training_samples)
        sample_value = training_samples[0]

        with pytest.raises(ValueError, match="count"):
            classifier.ablate(sample_value, count=0)
        with pytest.raises(ValueError, match="limit"):
            classifier.ablate(sample_value, limit=0)

    def test_document_classifier_rejects_unlabelled_or_single_class_training(
        self,
    ):
        """Training fails before feature preparation when labels are unsafe."""
        with pytest.raises(ValueError, match="every training document"):
            self.make_classifier().fit(
                (Sample(identifier="missing", content="some text"),)
            )

        with pytest.raises(ValueError, match="two classes"):
            self.make_classifier().fit(
                (
                    self.sample("one", "same class one", "only"),
                    self.sample("two", "same class two", "only"),
                )
            )

    def test_document_classifier_atomic_trusted_package_round_trip(
        self,
        tmp_path,
        training_samples,
        evaluation_samples,
    ):
        """Packages round-trip only after an explicit trust decision."""
        classifier = self.make_classifier().fit(training_samples)
        path = tmp_path / "document-model"
        artifact = classifier.save(path)

        assert artifact.path == str(path)
        assert len(artifact.digest) == 64
        # SEC-2: an unsigned package is refused with the reason, as bundles are.
        with pytest.raises(errors.ArtifactError, match="not signed"):
            Classifier.load(path)

        loaded = Classifier.load(path, trusted=True)
        assert loaded.digest == classifier.digest
        assert loaded.predict(evaluation_samples) == classifier.predict(
            evaluation_samples
        )
        with pytest.raises(FileExistsError):
            classifier.save(path)

        (path / "model.joblib").write_bytes(b"corrupted package")
        with pytest.raises(
            (EOFError, KeyError, ModuleNotFoundError, TypeError, ValueError)
        ):
            Classifier.load(path, trusted=True)

    def test_document_classifier_rejects_tampered_manifest(
        self,
        tmp_path,
        training_samples,
    ):
        """Manifest changes cannot silently alter the trusted package identity."""
        classifier = self.make_classifier().fit(training_samples)
        path = tmp_path / "document-model"
        classifier.save(path)

        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["model_digest"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(ValueError, match="model digest"):
            Classifier.load(path, trusted=True)

    def test_document_classifier_cleans_failed_atomic_replacement(
        self,
        monkeypatch,
        tmp_path,
        training_samples,
    ):
        """A failed package replacement leaves no misleading partial artifact."""
        classifier = self.make_classifier().fit(training_samples)
        target = tmp_path / "document-model"
        real_replace = os.replace

        def fail_replace(source, destination):
            """Inject a failure at the atomic directory replacement boundary."""
            if destination == target:
                raise OSError("injected replacement failure")
            real_replace(source, destination)

        monkeypatch.setattr(os, "replace", fail_replace)

        with pytest.raises(OSError, match="injected replacement failure"):
            classifier.save(target)

        assert not target.exists()
        assert tuple(tmp_path.glob(".document-model.*")) == ()

    def test_document_monitor_detects_profile_shift(self, training_samples):
        """Monitoring compares observed corpus evidence with a fixed snapshot."""
        reference = Dataset(samples=training_samples).curate()
        observed = Dataset(
            samples=(
                Sample(
                    identifier="observed-1", content="नमस्ते दुनिया", label="fruit"
                ),
                Sample(
                    identifier="observed-2", content="नमस्ते पानी", label="water"
                ),
            )
        )

        report = Monitor(reference, threshold=0.1).observe(observed)

        assert report.reference_hash == reference.dataset_hash
        assert report.observed_hash == observed.digest
        assert report.language > 0.1
        assert report.shifted
