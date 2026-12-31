"""Tests for the public non-tabular project surface on the kinds path.

`project.Modality` trains an in-memory preparer's rows on the shared engine
and seals a signed `kinds.package` it loads back verified; `Curator` signs
curation without modelling.
"""

import hashlib
import json
from pathlib import Path
from typing import cast

import numpy
import pandas
import pytest

import scmle.api.curator
import scmle.api.project
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import curation
from scmle.data.modalities import document
import scmle.models.registry
from scmle.pipeline import kinds
from scmle.pipeline.kinds import dossier
from scmle.pipeline.kinds import package
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import rows
import scmle.pipeline.kinds.preparers.document
from tests.golden import extras

KEY = "test-signing-key"
BUDGET = 300
"""Engine seconds of a test run: preparation alone took 64 to 90 s on a
shared, loaded machine, and the engine refuses a budget that leaves no trial
window, so the run gets room for that load rather than the 60 s default."""


class ExtensionTextAdapter(scmle.pipeline.kinds.preparers.document.Plaintext):
    """Test caller-owned adapter for a dataset family outside core enums."""

    modality = modalities.Bespoke(name="acme/point-cloud")


class TestAdmission:
    """A non-tabular run lists only candidates of the families its kind
    declares, with or without the deeplearning extra installed."""

    @staticmethod
    def frame():
        """Forty two-class rows of one numeric feature."""
        return pandas.DataFrame(
            {"f0": numpy.linspace(0, 1, 40), prepared.TARGET: [0, 1] * 20}
        )

    def check(self, admitted):
        """Every listed candidate is of a declared family, none excluded."""
        catalog = scmle.models.registry.Catalog.stock().adapters
        assert admitted.experimental
        assert {catalog[name].family for name in admitted.experimental} <= set(
            rows.FAMILIES
        )
        assert not set(admitted.families) & set(rows.FAMILIES)

    def test_with_the_extra_deep_learning_is_excluded(self):
        """The installed extra's deep-learning family is never planned."""
        extras.Extras.need("deeplearning")
        admitted = prepared.Table(frame=self.frame()).admit()

        self.check(admitted)
        assert "deep_learning" in admitted.families

    def test_without_the_extra_nothing_undeclared_is_listed(self, monkeypatch):
        """With every extra hidden the listing holds declared families only."""
        extras.Extras.hide(monkeypatch)
        admitted = prepared.Table(frame=self.frame()).admit()

        self.check(admitted)
        assert "deep_learning" not in admitted.families


class TestModalityProject:
    """The modality project tests."""

    @staticmethod
    def text_adapter() -> scmle.pipeline.kinds.preparers.document.Plaintext:
        """Build a small labelled text corpus with no duplicate text."""
        samples = tuple(
            document.Sample(
                identifier=f"text-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * (index + 2),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=samples)
        )

    @staticmethod
    def corpus(size: int) -> scmle.pipeline.kinds.preparers.document.Plaintext:
        """Build a labelled text corpus whose classes differ clearly in length."""
        samples = tuple(
            document.Sample(
                identifier=f"text-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * ((index % 5) + (12 if index % 2 else 2)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(size)
        )
        return scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=samples)
        )

    @pytest.fixture(scope="module")
    def ran(self, tmp_path_factory):
        """One opted-in text run on the shared engine, sealed and loaded."""
        root = tmp_path_factory.mktemp("modality")
        project = scmle.api.project.Modality(
            self.corpus(80), KEY, experimental_opt_in=True, directory=root
        )
        return project, project.run(BUDGET)

    def test_modality_project_trains_seals_and_verifies_a_package(self, ran):
        """`run` trains on the engine, seals the package and loads it verified."""
        project, model = ran

        assert isinstance(model, package.Model)
        assert model.modality == "text"
        assert (project.destination / package.RECORD).is_file()
        assert (project.directory / "engine").is_dir()
        assert model.package.digests["dataset"] == project.adapter.digest
        assert model.predict(project.adapter.samples[:2]).shape == (2,)
        assert package.Model.load(project.adapter, project.destination, KEY)
        with pytest.raises(errors.InputError, match="exists"):
            project.run(BUDGET)

    def test_built_in_modality_stays_experimental(self, ran):
        """A built-in modality trains under experimental records only.

        Also enforces docs/BREADTH.md:50.
        Also enforces website/src/pages/docs/migrations.astro:25.
        Also enforces website/src/pages/docs/modalities.astro:128.
        Also enforces website/src/learn/breadth.html:27.
        """
        project = ran[0]
        name = prepared.Preparer.resolve(project.adapter.modality.value)
        table = prepared.Table.tabulate(project.adapter)

        assert {record.status for record in kinds.KINDS[name].declare()} == {
            capabilities.Status.EXPERIMENTAL
        }
        assert table.admit().experimental

    def test_modality_project_rejects_invalid_configuration(self, tmp_path):
        """Configuration errors are explicit before an engine run can start."""
        with pytest.raises(errors.KindError, match="Preparer"):
            scmle.api.project.Modality(
                cast("prepared.Preparer", object()),
                "key",
                experimental_opt_in=True,
                directory=tmp_path,
            )
        with pytest.raises(errors.InputError, match="signing key"):
            scmle.api.project.Modality(
                self.text_adapter(),
                "",
                experimental_opt_in=True,
                directory=tmp_path,
            )
        with pytest.raises(errors.KindError, match="seed"):
            scmle.api.project.Modality(
                self.text_adapter(),
                "key",
                experimental_opt_in=True,
                directory=tmp_path,
                seed=True,
            )

    def test_modality_project_can_cancel_before_publication(self, tmp_path):
        """Cancellation prevents an engine run and a package from appearing."""
        project = scmle.api.project.Modality(
            self.text_adapter(),
            "key",
            experimental_opt_in=True,
            directory=tmp_path / "cancelled",
        )

        project.cancel()

        with pytest.raises(errors.CancelledError, match="cancelled"):
            project.run()
        assert project.cancelled is True
        assert not project.destination.exists()
        assert not (tmp_path / "cancelled" / "engine").exists()

    def test_cancelling_a_modality_mid_train_stops_its_engine_run(
        self, tmp_path, monkeypatch
    ):
        """A cancel during training sets the event the engine run checks."""
        modality = scmle.api.project.Modality(
            self.text_adapter(),
            "key",
            experimental_opt_in=True,
            directory=tmp_path / "midway",
        )
        seen = {}

        def run(engine):
            modality.cancel()
            seen["event"] = engine.orchestrator.event.is_set()
            seen["cancelled"] = engine.cancelled
            raise errors.CancelledError("engine run cancelled", {})

        monkeypatch.setattr(scmle.api.project.Project, "run", run)

        with pytest.raises(errors.CancelledError, match="engine run cancelled"):
            modality.train()
        assert seen == {"event": True, "cancelled": True}

    def test_modality_project_rejects_file_output(self, tmp_path):
        """A file cannot be used as the output directory."""
        output = Path(tmp_path) / "output"
        output.write_text("occupied", encoding="utf-8")
        project = scmle.api.project.Modality(
            self.text_adapter(),
            "key",
            experimental_opt_in=True,
            directory=output,
        )

        with pytest.raises(errors.InputError, match="directory"):
            project.run()

    def test_modality_project_refuses_an_extension_without_a_kind(
        self, tmp_path, monkeypatch
    ):
        """An extension family is refused by name, not run under another kind.

        The refusal comes before curation, so no curation work is spent on a
        run that cannot train. Also enforces
        website/src/pages/docs/modalities.astro:128.
        """
        adapter = ExtensionTextAdapter(self.text_adapter().dataset)
        curated = []
        monkeypatch.setattr(
            adapter, "curate", lambda: curated.append(True), raising=False
        )
        project = scmle.api.project.Modality(
            adapter,
            KEY,
            experimental_opt_in=True,
            directory=tmp_path / "extension-run",
        )

        with pytest.raises(capabilities.UnsupportedError) as caught:
            project.run()

        assert caught.value.details["modality"] == "extension:acme/point-cloud"
        assert not curated
        assert not project.destination.exists()
        assert not (project.directory / "engine").exists()

    def test_modality_curation_project_accepts_unlabeled_data_without_modelling(
        self,
        tmp_path,
    ):
        """Curation remains available when a classification baseline is invalid.

        Also enforces website/src/pages/docs/extensions.astro:158.
        """
        samples = tuple(
            document.Sample(
                identifier=f"unlabelled-{index}",
                content=f"raw record {index}",
            )
            for index in range(3)
        )
        adapter = scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=samples)
        )

        result = scmle.api.curator.Curator(
            adapter,
            "test-signing-key",
            directory=tmp_path / "curation",
        ).run()

        assert result.modality == "text"
        assert result.samples == 3
        assert result.curation["samples"] == 3
        assert result.card["privacy"]["status"] == "not_assessed"
        assert result.card["manifest"]["task"] == "not_declared"
        assert Path(result.path).is_file()

        restored = dossier.Curation.load(result.path, "test-signing-key")
        assert restored == result
        assert json.loads(Path(result.path).read_text(encoding="utf-8")) == (
            result.encode()
        )
        tampered = json.loads(Path(result.path).read_text(encoding="utf-8"))
        tampered["card"]["intended_use"] = "tampered"
        Path(result.path).write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(
            ValueError,
            match=r"signature does not verify|digest does not match evidence",
        ):
            dossier.Curation.load(result.path, "test-signing-key")
        with pytest.raises(
            ValueError,
            match=r"signature does not verify|digest does not match evidence",
        ):
            scmle.api.curator.Curator(
                adapter,
                "test-signing-key",
                directory=tmp_path / "curation",
            ).run()

    def test_modality_curation_project_reuses_identical_artifact(
        self, tmp_path
    ):
        """A verified identical publication is idempotent and not replaced."""
        project = scmle.api.curator.Curator(
            self.text_adapter(),
            "test-signing-key",
            directory=tmp_path / "curation",
        )

        first = project.run()
        original_bytes = Path(first.path).read_bytes()

        second = project.run()

        assert second == first
        assert second.encode() == first.encode()
        assert Path(first.path).read_bytes() == original_bytes

    def test_modality_curation_project_rejects_identity_conflict_without_overwrite(
        self,
        tmp_path,
    ):
        """A valid artifact for another dataset remains untouched and fails."""
        output_dir = tmp_path / "curation"
        first = scmle.api.curator.Curator(
            self.text_adapter(), "test-signing-key", directory=output_dir
        ).run()
        original_bytes = Path(first.path).read_bytes()
        samples = list(self.text_adapter().dataset.samples)
        samples[0] = document.Sample(
            identifier=samples[0].identifier,
            content="different source content",
            label=samples[0].label,
        )
        changed_adapter = scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=tuple(samples))
        )

        with pytest.raises(
            ValueError,
            match="dataset_hash does not match current adapter",
        ):
            scmle.api.curator.Curator(
                changed_adapter, "test-signing-key", directory=output_dir
            ).run()

        assert Path(first.path).read_bytes() == original_bytes

    def test_modality_curation_project_rejects_unsigned_artifact_tampering(
        self,
        tmp_path,
    ):
        """A verified signature cannot authorize unknown record content."""
        project = scmle.api.curator.Curator(
            self.text_adapter(),
            "test-signing-key",
            directory=tmp_path / "curation",
        )
        result = project.run()
        artifact = Path(result.path)
        record = json.loads(artifact.read_text(encoding="utf-8"))
        record["unexpected"] = "tampered"
        artifact.write_text(json.dumps(record), encoding="utf-8")

        with pytest.raises(
            ValueError, match="canonical content does not match current adapter"
        ):
            project.run()

    def test_extension_curation_adapter_accepts_arbitrary_records_without_model_hooks(
        self,
        tmp_path,
    ):
        """Curation-only extensions do not implement unused modelling methods."""
        extension = modalities.Bespoke(name="acme/point-cloud")
        records = ({"x": 1, "y": 2}, {"x": 3, "y": 4})
        dataset_hash = hashlib.sha256(b"point-cloud-snapshot-1").hexdigest()
        report = curation.Curation(
            modality=extension.value,
            dataset_hash=dataset_hash,
            samples=len(records),
            profile={"record_type": "point", "dimensions": 2},
        )
        adapter = dossier.Extension(
            extension=extension,
            records=records,
            identity=dataset_hash,
            callback=lambda: report,
            limitations=(
                "The caller owns point-cloud decoding and validation.",
            ),
        )

        assert not isinstance(adapter, prepared.Preparer)
        result = scmle.api.curator.Curator(
            adapter,
            "test-signing-key",
            directory=tmp_path / "point-cloud-curation",
        ).run()

        assert result.modality == "extension:acme/point-cloud"
        assert result.samples == 2
        assert result.card["manifest"]["task"] == "not_declared"

    def test_extension_curation_adapter_rejects_detached_report(self):
        """A curation callback cannot publish evidence for another snapshot.

        Also enforces website/src/pages/docs/extensions.astro:171.
        """
        extension = modalities.Bespoke(name="acme/point-cloud")
        report = curation.Curation(
            modality=extension.value,
            dataset_hash="different-snapshot",
            samples=1,
            profile={},
        )
        adapter = dossier.Extension(
            extension=extension,
            records=({"x": 1},),
            identity=hashlib.sha256(b"declared-snapshot").hexdigest(),
            callback=lambda: report,
            limitations=("The caller owns validation.",),
        )

        with pytest.raises(ValueError, match="hash does not match"):
            adapter.curate()

    def test_extension_curation_adapter_rejects_non_digest_identity(self):
        """The dataset identity must be the SHA-256 digest the card records.

        A free-text identity used to pass construction and fail later, inside
        the dataset card, after the curation callback had run.
        """
        extension = modalities.Bespoke(name="acme/point-cloud")
        with pytest.raises(ValueError, match="SHA-256 hex digest"):
            dossier.Extension(
                extension=extension,
                records=({"x": 1},),
                identity="sha256-of-the-immutable-snapshot",
                callback=lambda: None,
                limitations=("The caller owns validation.",),
            )

    def test_extension_curation_adapter_accepts_empty_raw_snapshot(
        self, tmp_path
    ):
        """Empty snapshots remain valid curation evidence without modelling.

        Also enforces website/src/pages/docs/extensions.astro:158.
        """
        extension = modalities.Bespoke(name="acme/empty-stream")
        dataset_hash = hashlib.sha256(b"empty-snapshot").hexdigest()
        adapter = dossier.Extension(
            extension=extension,
            records=(),
            identity=dataset_hash,
            callback=lambda: curation.Curation(
                modality=extension.value,
                dataset_hash=dataset_hash,
                samples=0,
                profile={"record_type": "event", "empty": True},
            ),
            limitations=("The caller owns source availability checks.",),
        )

        result = scmle.api.curator.Curator(
            adapter,
            "test-signing-key",
            directory=tmp_path / "empty-curation",
        ).run()

        assert result.samples == 0
        assert result.curation["profile"]["empty"] is True
