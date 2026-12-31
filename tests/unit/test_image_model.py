"""Tests for the bounded image modelling lifecycle."""

import io
import json
import math

import pytest

from scmle.contracts import errors
from scmle.data.modalities import image
from scmle.models.images import Classifier
from scmle.models.images import Config
from scmle.models.images import Monitor

try:
    from PIL import Image
except ImportError:
    Image = None


PILLOW_SKIP = pytest.mark.skipif(
    Image is None,
    reason="Pillow-backed image model test requires the optional dependency",
)


class TestImageModel:
    """The image model tests."""

    @staticmethod
    def png_bytes(color, size=(4, 4)):
        """Create a deterministic RGB PNG fixture."""
        canvas = Image.new("RGB", size, color)
        output = io.BytesIO()
        canvas.save(output, format="PNG")
        return output.getvalue()

    @staticmethod
    def sample(source: str, color, label: str) -> image.Sample:
        """Create a labelled image fixture."""
        return image.Sample.parse(
            TestImageModel.png_bytes(color), source, label=label
        )

    @pytest.fixture
    def training_data(self) -> image.Dataset:
        """Return a deterministic binary image-training fixture."""
        return image.Dataset(
            samples=(
                self.sample("red-1.png", (255, 0, 0), "red"),
                self.sample("red-2.png", (220, 10, 10), "red"),
                self.sample("blue-1.png", (0, 0, 255), "blue"),
                self.sample("blue-2.png", (10, 10, 220), "blue"),
            )
        )

    @pytest.fixture
    def evaluation_data(self) -> image.Dataset:
        """Return held-out images with both labels represented."""
        return image.Dataset(
            samples=(
                self.sample("red-test.png", (250, 20, 20), "red"),
                self.sample("blue-test.png", (20, 20, 250), "blue"),
            )
        )

    @staticmethod
    def make_classifier() -> Classifier:
        """Return a small deterministic image baseline."""
        return Classifier(Config(size=(2, 2), max_iter=200))

    @PILLOW_SKIP
    def test_image_classifier_fits_evaluates_and_explains(
        self,
        training_data,
        evaluation_data,
    ):
        """The baseline exposes image modelling and pixel evidence."""
        classifier = self.make_classifier().fit(training_data)

        evaluation = classifier.evaluate(evaluation_data)
        overview = classifier.overview(count=5)
        spotlight = classifier.spotlight(evaluation_data.samples[0])

        assert classifier.fitted
        assert set(classifier.predict(evaluation_data)) == {"red", "blue"}
        assert len(classifier.predict_proba(evaluation_data)) == 2
        assert evaluation.accuracy == 1.0
        assert evaluation.macro_f1 == 1.0
        assert math.isfinite(evaluation.log_loss)
        assert overview.input_hash is None
        assert overview.terms
        assert spotlight.input_hash == evaluation_data.samples[0].content_hash
        assert spotlight.terms

        occlusion = classifier.occlude(
            evaluation_data.samples[0], count=3, patch=(1, 1)
        )
        assert occlusion.method == "occlusion_pixel_region"
        assert occlusion.input_hash == evaluation_data.samples[0].content_hash
        assert len(occlusion.terms) == 3
        assert all("region[" in term[0] for term in occlusion.terms)
        assert all(
            math.isfinite(value) and term for term, value in occlusion.terms
        )

    @PILLOW_SKIP
    def test_image_occlusion_rejects_invalid_configuration(self, training_data):
        """Occlusion validates its output and transformed patch boundaries."""
        classifier = self.make_classifier().fit(training_data)
        sample_value = training_data.samples[0]

        with pytest.raises(ValueError, match="count"):
            classifier.occlude(sample_value, count=0)
        with pytest.raises(ValueError, match="patch"):
            classifier.occlude(sample_value, patch=(0, 1))

    @PILLOW_SKIP
    def test_image_classifier_rejects_unsafe_training_data(self, training_data):
        """Training refuses missing labels, duplicates, and one-class data."""
        with pytest.raises(ValueError, match="every training image"):
            self.make_classifier().fit(
                image.Dataset(
                    samples=(
                        image.Sample.parse(self.png_bytes((1, 2, 3)), "raw"),
                    )
                )
            )

        with pytest.raises(ValueError, match="duplicate content"):
            self.make_classifier().fit(
                image.Dataset(
                    samples=(
                        self.sample("one.png", (100, 0, 0), "red"),
                        self.sample("two.png", (100, 0, 0), "blue"),
                    )
                )
            )

        with pytest.raises(ValueError, match="two classes"):
            self.make_classifier().fit(
                image.Dataset(
                    samples=(
                        self.sample("one.png", (100, 0, 0), "red"),
                        self.sample("two.png", (120, 0, 0), "red"),
                    )
                )
            )

    @PILLOW_SKIP
    def test_image_classifier_package_round_trip_and_tamper_rejection(
        self,
        tmp_path,
        training_data,
        evaluation_data,
    ):
        """Image packages require trust and verify their manifest identities."""
        classifier = self.make_classifier().fit(training_data)
        path = tmp_path / "image-model"
        artifact = classifier.save(path)

        # SEC-2: an unsigned package is refused with the reason, as bundles are.
        with pytest.raises(errors.ArtifactError, match="not signed"):
            Classifier.load(path)

        loaded = Classifier.load(path, trusted=True)
        assert loaded.digest == classifier.digest
        assert loaded.predict(evaluation_data) == classifier.predict(
            evaluation_data
        )

        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["model_digest"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="model digest"):
            Classifier.load(artifact.path, trusted=True)

    @PILLOW_SKIP
    def test_image_monitor_detects_mean_pixel_shift(self, training_data):
        """Monitoring compares image profile evidence against a fixed snapshot."""
        reference = training_data.curate(profile_size=(2, 2))
        observed = image.Dataset(
            samples=(self.sample("observed.png", (0, 255, 0), "green"),)
        )

        report = Monitor(reference, threshold=0.1).observe(observed)

        assert report.reference_hash == reference.dataset_hash
        assert report.observed_hash == observed.curate().dataset_hash
        assert report.pixels > 0.1
        assert report.shifted
