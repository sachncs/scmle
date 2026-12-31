"""Parity of the kinds path with the deleted modality lifecycle (plan 1.J).

The remaining gaps the kinds path closes here: signed curation records
(`kinds.dossier`), a `text` kind (the in-memory `Plaintext`'s), a signed
modality package with prediction (`kinds.package`), explanation stability
per modality with the independent ground-truth option
(`kinds.explanation`) and serving raw payloads through a caller's decoder
(`serving.modality.Service` over a `kinds.package.Model`).
"""

import json
import shutil
import urllib.request

import numpy
import pytest

from scmle.api import curator
from scmle.api import project
from scmle.artifacts.bundle import layout
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.contracts import tasks
import scmle.data.modalities.document
from scmle.explainability import quality
from scmle.pipeline import kinds
from scmle.pipeline.kinds import document
from scmle.pipeline.kinds import dossier
from scmle.pipeline.kinds import explanation
from scmle.pipeline.kinds import package
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import rows
from scmle.pipeline.kinds import text
import scmle.pipeline.kinds.preparers.document
from scmle.serving import modality

KEY = "lifecycle-key"
BUDGET = 300
"""Engine seconds of a test run: preparation alone took 64 to 90 s on a
shared, loaded machine, and the engine refuses a budget that leaves no trial
window, so the run gets room for that load rather than the 60 s default."""


class Referenced(scmle.pipeline.kinds.preparers.document.Document):
    """A document preparer that holds an independent reference per sample."""

    expected = ("character_count",)

    def corroborate(self, sample, feature_names):
        return quality.Truth(
            method="finite_difference_local_attribution",
            reference="length is the class by construction",
            features=self.expected,
            overlap=1.0,
        )


class Decoder(modality.Decoder):
    """Raw document payloads: each sample's text as it arrived."""

    def decode(self, payload):
        if not isinstance(payload, dict) or not isinstance(
            payload.get("samples"), list
        ):
            raise errors.KindError("payload must contain a samples list")
        return tuple(
            scmle.data.modalities.document.Sample(
                identifier=str(record["id"]), content=str(record["content"])
            )
            for record in payload["samples"]
        )

    def schema(self):
        return {"type": "object", "sample_fields": ["id", "content"]}


class TestLifecycleKinds:
    """The lifecycle kinds tests."""

    @staticmethod
    def notes(root, count=6):
        """Class folders of plain-text notes, `count` per class."""
        for label in ("calm", "storm"):
            (root / label).mkdir(parents=True)
            for index in range(count):
                body = f"{label} note {index} " * (index + 2)
                (root / label / f"{index}.txt").write_text(
                    body, encoding="utf-8"
                )
        return root

    def test_the_text_kind_is_registered_under_its_modality(self):
        """`text` has a kind of its own, so it trains on the shared engine."""
        assert kinds.KINDS["text"] is text.TEXT
        assert isinstance(text.TEXT, kinds.Kind)
        assert isinstance(text.TEXT, document.Document)
        assert prepared.Preparer.resolve(modalities.Modality.TEXT) == "text"

    def test_the_text_kind_reads_plain_text_into_keyed_rows(self, tmp_path):
        """Each note becomes a row with its text, counts, label and split key."""
        root = self.notes(tmp_path / "notes")
        spec = tasks.Config(
            data=tasks.Dataset(uri=str(root), target="label", modality="text")
        )

        frame, stream = text.TEXT.read(spec)

        assert stream is None
        assert len(frame) == 12
        assert set(frame["label"]) == {"calm", "storm"}
        assert {document.TEXT, rows.KEY} <= set(frame.columns)

    def test_the_text_kind_refuses_a_pdf(self, tmp_path):
        """Plain text means no PDF: a PDF in the folders is refused by name."""
        root = self.notes(tmp_path / "notes", count=2)
        (root / "calm" / "scan.pdf").write_bytes(b"%PDF-1.4 not text")
        spec = tasks.Config(
            data=tasks.Dataset(uri=str(root), target="label", modality="text")
        )

        with pytest.raises(errors.DataError, match="pdf"):
            text.TEXT.read(spec)

    def test_the_text_kind_declares_text_records(self):
        """Its capability records name the text modality, experimental."""
        declared = text.TEXT.declare()

        assert declared
        assert {record.key.modality for record in declared} == {
            capabilities.Modality.TEXT
        }
        assert {record.status for record in declared} == {
            capabilities.Status.EXPERIMENTAL
        }

    @staticmethod
    def corpus(size=120):
        """A labelled two-class corpus whose classes differ clearly in length."""
        return scmle.data.modalities.document.Dataset(
            samples=tuple(
                scmle.data.modalities.document.Sample(
                    identifier=f"doc-{index}",
                    content=("alpha signal " if index % 2 else "beta signal ")
                    * ((index % 5) + (12 if index % 2 else 2)),
                    label="alpha" if index % 2 else "beta",
                )
                for index in range(size)
            )
        )

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        """One run of the corpus on the shared engine, sealed as a package."""
        root = tmp_path_factory.mktemp("trained")
        adapter = scmle.pipeline.kinds.preparers.document.Document(
            self.corpus()
        )
        run = project.Modality(
            adapter, KEY, directory=root / "run", experimental_opt_in=True
        ).train(BUDGET)
        package.Package.seal(run, adapter, root / "package", KEY)
        return run, adapter, root / "package"

    def test_a_sealed_package_predicts_what_the_run_predicts(self, trained):
        """The signed package scores raw samples as the run scores their rows."""
        run, adapter, directory = trained
        model = package.Model.load(adapter, directory, KEY)
        samples = adapter.samples[:7]
        rows_of = prepared.Table.tabulate(adapter).frame.iloc[:7][
            list(model.names)
        ]

        assert model.modality == "document"
        assert list(model.predict(samples)) == list(run.bundle.predict(rows_of))
        numpy.testing.assert_allclose(
            model.predict_proba(samples), run.bundle.predict_proba(rows_of)
        )
        health = model.health()
        assert health["package_verified"] is True
        assert health["training_dataset_hash"] == adapter.digest
        assert health["model_sha256"] == model.digest

    def test_a_package_refuses_another_key_modality_or_tampering(
        self, trained, tmp_path
    ):
        """Every binding of the record is checked before the bundle is read."""
        run, adapter, directory = trained
        with pytest.raises(errors.InputError, match="signature"):
            package.Model.load(adapter, directory, "another-key")
        with pytest.raises(errors.InputError, match="modality"):
            package.Model.load(
                scmle.pipeline.kinds.preparers.document.Plaintext(
                    self.corpus()
                ),
                directory,
                KEY,
            )
        with pytest.raises(errors.InputError, match="exists"):
            package.Package.seal(run, adapter, directory, KEY)
        copy = tmp_path / "copy"
        shutil.copytree(directory, copy)
        manifest = copy / package.BUNDLE / layout.MANIFEST_FILE
        manifest.write_text(manifest.read_text() + " ", encoding="utf-8")
        with pytest.raises(errors.InputError, match="manifest"):
            package.Model.load(adapter, copy, KEY)
        record = copy / package.RECORD
        stored = json.loads(record.read_text())
        stored["features"] = list(reversed(stored["features"]))
        record.write_text(json.dumps(stored), encoding="utf-8")
        with pytest.raises(errors.InputError, match="signature"):
            package.Model.load(adapter, copy, KEY)

    def test_explanation_stability_is_measured_for_the_modality(self, trained):
        """The local explanation's stability is scored and bounded."""
        adapter, directory = trained[1:]
        model = package.Model.load(adapter, directory, KEY)

        found = explanation.Explainer(model=model).explain(adapter.samples[:12])

        assert found["modality"] == "document"
        stability = found["stability"]
        assert 0.0 <= stability["score"] <= 1.0
        assert stability["passed"] == (
            stability["informative"] and stability["score"] >= 0.9
        )
        assert stability["samples"] == 12
        assert found["independent_ground_truth"]["status"] == "not_available"

    def test_independent_ground_truth_is_required_when_asked(self, trained):
        """Without references the option fails; with them it is evaluated."""
        adapter, directory = trained[1:]
        model = package.Model.load(adapter, directory, KEY)
        with pytest.raises(errors.InputError, match="ground-truth"):
            explanation.Explainer(model=model).explain(
                adapter.samples[:4], independent=True
            )

        witness = package.Model.load(Referenced(self.corpus()), directory, KEY)
        found = explanation.Explainer(model=witness).explain(
            witness.adapter.samples[:4]
        )

        suite = found["independent_ground_truth"]
        assert suite["status"] == "available"
        assert suite["references"] == 4
        assert suite["passed"] is (suite["minimum_overlap_score"] == 1.0)

    def test_the_modality_server_serves_raw_payloads_through_the_package(
        self,
        trained,
    ):
        """`serving.modality.Service` scores raw payloads with a kinds package."""
        adapter, directory = trained[1:]
        model = package.Model.load(adapter, directory, KEY)
        service = modality.Service(model, Decoder())
        service.start()
        try:
            texts = ["alpha signal " * 14, "beta signal " * 3]
            body = json.dumps(
                {
                    "samples": [
                        {"id": f"raw-{index}", "content": content}
                        for index, content in enumerate(texts)
                    ]
                }
            ).encode()
            call = urllib.request.Request(
                f"{service.address}/predict",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(call) as response:
                answer = json.loads(response.read())
            with urllib.request.urlopen(
                f"{service.address}/schema"
            ) as response:
                schema = json.loads(response.read())
        finally:
            service.stop()

        expected = model.predict(Decoder().decode(json.loads(body)))
        assert answer["predictions"] == expected.tolist()
        assert answer["modality"] == "document"
        assert answer["artifact_digest"] == "sha256:" + model.digest
        assert schema["feature_names"] == list(model.names)

    def test_curation_is_signed_on_the_kinds_path(self, tmp_path):
        """`api.curator.Curator` writes a `kinds.dossier` record that verifies."""
        adapter = scmle.pipeline.kinds.preparers.document.Document(
            self.corpus(10)
        )

        made = curator.Curator(adapter, KEY, directory=tmp_path).run()
        loaded = dossier.Curation.load(made.path, KEY)

        assert isinstance(made, dossier.Curation)
        assert loaded.digest == made.digest
        assert loaded.modality == "document"
        assert loaded.samples == 10
        with pytest.raises(errors.InputError, match="signature"):
            dossier.Curation.load(made.path, "another-key")

    def test_a_preparer_wrapping_a_dataset_inherits_its_curation(self):
        """`Preparer.curate` returns the wrapped dataset's own report."""
        adapter = scmle.pipeline.kinds.preparers.document.Document(
            self.corpus(10)
        )

        assert "curate" not in vars(type(adapter))
        assert adapter.curate() == adapter.dataset.curate()
