"""Tests for the public non-tabular lifecycle project surface."""

import hashlib
import json
import pathlib
from pathlib import Path
from typing import cast

import pytest

import scmle.api.project
from scmle.contracts import modalities
from scmle.data.modalities import curation
from scmle.data.modalities import document
from scmle.pipeline import modality_lifecycle
import scmle.pipeline.modality_lifecycle


def text_adapter() -> modality_lifecycle.Plaintext:
    """Build a small labelled text corpus for the public API test."""
    samples = tuple(
        document.Sample(
            identifier=f"text-{index}",
            content=("alpha signal " if index % 2 else "beta signal ")
            * (index + 2),
            label="alpha" if index % 2 else "beta",
        )
        for index in range(12)
    )
    return modality_lifecycle.Plaintext(document.Dataset(samples))


class ExtensionTextAdapter(modality_lifecycle.Plaintext):
    """Test caller-owned adapter for a dataset family outside core enums."""

    modality = modalities.Bespoke("acme/point-cloud")


def test_modality_project_runs_and_persists_all_stages(tmp_path):
    """The public project surface preserves the complete lifecycle contract."""
    # Enforces docs/BREADTH.md:50.
    project = scmle.api.project.Modality(
        text_adapter(),
        "test-signing-key",
        experimental_opt_in=True,
        directory=tmp_path / "run",
    )

    report = project.run()

    assert report.modality == "text"
    assert len(report.evidence) == 15
    assert project.declaration().status.value == "experimental"
    assert (tmp_path / "run" / "model" / "manifest.json").is_file()
    assert (tmp_path / "run" / "modality_lifecycle.json").is_file()
    predictor = scmle.pipeline.modality_lifecycle.Predictor.load(
        project.adapter,
        report.package.path,
        "test-signing-key",
    )
    assert predictor.predict(project.adapter.samples[:2]).shape == (2,)


def test_built_in_modality_states_why_it_stays_experimental(tmp_path):
    """A built-in modality off the shared engine names its parity gap.

    Also enforces website/src/pages/docs/migrations.astro:25.
    Also enforces website/src/pages/docs/modalities.astro:123.
    Also enforces website/src/learn/breadth.html:27.
    """
    project = scmle.api.project.Modality(
        text_adapter(),
        "test-signing-key",
        experimental_opt_in=True,
        directory=tmp_path / "run",
    )
    project.run()

    declaration = project.declaration()

    assert declaration.status is modalities.Status.EXPERIMENTAL
    assert declaration.limitations[-1] == modality_lifecycle.constants.SHORTFALL
    assert "cross-validation" in declaration.limitations[-1]


def test_modality_project_rejects_invalid_configuration(tmp_path):
    """Configuration errors are explicit before a lifecycle can start."""
    with pytest.raises(TypeError, match="Preparer"):
        scmle.api.project.Modality(
            cast("modality_lifecycle.Preparer", object()),
            "key",
            experimental_opt_in=True,
            directory=tmp_path,
        )
    with pytest.raises(ValueError, match="signing_key"):
        scmle.api.project.Modality(
            text_adapter(), "", experimental_opt_in=True, directory=tmp_path
        )

    project = scmle.api.project.Modality(
        text_adapter(),
        "key",
        experimental_opt_in=True,
        directory=tmp_path / "run",
    )
    with pytest.raises(RuntimeError, match="run must complete"):
        project.declaration()


def test_modality_project_can_cancel_before_publication(tmp_path):
    """Cancellation prevents a modality package and report from appearing."""
    project = scmle.api.project.Modality(
        text_adapter(),
        "key",
        experimental_opt_in=True,
        directory=tmp_path / "cancelled",
    )

    project.cancel()

    with pytest.raises(
        modality_lifecycle.AbortedError,
        match="cancelled at a stage boundary",
    ):
        project.run()
    assert project.cancellation.is_cancelled() is True
    assert not (tmp_path / "cancelled" / "model").exists()
    assert not (tmp_path / "cancelled" / "modality_lifecycle.json").exists()


def test_modality_project_can_require_independent_explanation_ground_truth(
    tmp_path,
):
    """Production-configured runs fail before publishing an unverified package."""
    project = scmle.api.project.Modality(
        text_adapter(),
        "key",
        experimental_opt_in=True,
        directory=tmp_path / "run",
        independent=True,
    )

    with pytest.raises(
        ValueError,
        match="independent explanation ground-truth suite is required",
    ):
        project.run()

    assert not (tmp_path / "run" / "modality_lifecycle.json").exists()
    assert not (tmp_path / "run" / "model" / "manifest.json").exists()


def test_modality_project_rejects_file_output(tmp_path):
    """A file cannot be used as the lifecycle output directory."""
    output = Path(tmp_path) / "output"
    output.write_text("occupied", encoding="utf-8")
    project = scmle.api.project.Modality(
        text_adapter(), "key", experimental_opt_in=True, directory=output
    )

    with pytest.raises(ValueError, match="output_dir"):
        project.run()


def test_modality_project_preserves_extension_identity_and_status(tmp_path):
    """Arbitrary dataset families use the lifecycle without support inflation.

    Also enforces website/src/pages/docs/modalities.astro:123.
    """
    project = scmle.api.project.Modality(
        ExtensionTextAdapter(text_adapter().dataset),
        "test-signing-key",
        experimental_opt_in=True,
        directory=tmp_path / "extension-run",
    )

    report = project.run()
    declaration = project.declaration()

    assert report.modality == "extension:acme/point-cloud"
    assert report.documentation["status"] == "extension-only"
    assert declaration.modality == ExtensionTextAdapter.modality
    assert declaration.status is modalities.Status.EXTENSION_ONLY
    assert declaration.complete
    assert modality_lifecycle.constants.SHORTFALL not in declaration.limitations
    assert pathlib.PurePath(report.package.path).name == "model"


def test_modality_curation_project_accepts_unlabeled_data_without_modelling(
    tmp_path,
):
    """Curation remains available when a classification baseline is invalid.

    Also enforces website/src/pages/docs/extensions.astro:155.
    """
    samples = tuple(
        document.Sample(
            identifier=f"unlabelled-{index}",
            content=f"raw record {index}",
        )
        for index in range(3)
    )
    adapter = modality_lifecycle.Plaintext(document.Dataset(samples))

    result = scmle.api.project.Curator(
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

    restored = scmle.pipeline.modality_lifecycle.Curation.load(
        result.path, "test-signing-key"
    )
    assert restored == result
    assert json.loads(Path(result.path).read_text(encoding="utf-8")) == (
        result.to_dict()
    )
    tampered = json.loads(Path(result.path).read_text(encoding="utf-8"))
    tampered["card"]["intended_use"] = "tampered"
    Path(result.path).write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"signature does not verify|digest does not match evidence",
    ):
        scmle.pipeline.modality_lifecycle.Curation.load(
            result.path, "test-signing-key"
        )
    with pytest.raises(
        ValueError,
        match=r"signature does not verify|digest does not match evidence",
    ):
        scmle.api.project.Curator(
            adapter,
            "test-signing-key",
            directory=tmp_path / "curation",
        ).run()


def test_modality_curation_project_reuses_identical_artifact(tmp_path):
    """A verified identical publication is idempotent and not replaced."""
    project = scmle.api.project.Curator(
        text_adapter(),
        "test-signing-key",
        directory=tmp_path / "curation",
    )

    first = project.run()
    original_bytes = Path(first.path).read_bytes()

    second = project.run()

    assert second == first
    assert second.to_dict() == first.to_dict()
    assert Path(first.path).read_bytes() == original_bytes


def test_modality_curation_project_rejects_identity_conflict_without_overwrite(
    tmp_path,
):
    """A valid artifact for another dataset remains untouched and fails."""
    output_dir = tmp_path / "curation"
    first = scmle.api.project.Curator(
        text_adapter(), "test-signing-key", directory=output_dir
    ).run()
    original_bytes = Path(first.path).read_bytes()
    samples = list(text_adapter().dataset.samples)
    samples[0] = document.Sample(
        identifier=samples[0].identifier,
        content="different source content",
        label=samples[0].label,
    )
    changed_adapter = modality_lifecycle.Plaintext(
        document.Dataset(tuple(samples))
    )

    with pytest.raises(
        ValueError,
        match="dataset_hash does not match current adapter",
    ):
        scmle.api.project.Curator(
            changed_adapter, "test-signing-key", directory=output_dir
        ).run()

    assert Path(first.path).read_bytes() == original_bytes


def test_modality_curation_project_rejects_unsigned_artifact_tampering(
    tmp_path,
):
    """A verified signature cannot authorize unknown record content."""
    project = scmle.api.project.Curator(
        text_adapter(),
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
    tmp_path,
):
    """Curation-only extensions do not implement unused modelling methods."""
    extension = modalities.Bespoke("acme/point-cloud")
    records = ({"x": 1, "y": 2}, {"x": 3, "y": 4})
    dataset_hash = hashlib.sha256(b"point-cloud-snapshot-1").hexdigest()
    report = curation.Curation(
        modality=extension.value,
        dataset_hash=dataset_hash,
        samples=len(records),
        profile={"record_type": "point", "dimensions": 2},
    )
    adapter = scmle.pipeline.modality_lifecycle.Extension(
        extension=extension,
        records=records,
        identity=dataset_hash,
        callback=lambda: report,
        limitations=("The caller owns point-cloud decoding and validation.",),
    )

    assert not isinstance(adapter, modality_lifecycle.Preparer)
    result = scmle.api.project.Curator(
        adapter,
        "test-signing-key",
        directory=tmp_path / "point-cloud-curation",
    ).run()

    assert result.modality == "extension:acme/point-cloud"
    assert result.samples == 2
    assert result.card["manifest"]["task"] == "not_declared"


def test_extension_curation_adapter_rejects_detached_report():
    """A curation callback cannot publish evidence for another snapshot.

    Also enforces website/src/pages/docs/extensions.astro:168.
    """
    extension = modalities.Bespoke("acme/point-cloud")
    report = curation.Curation(
        modality=extension.value,
        dataset_hash="different-snapshot",
        samples=1,
        profile={},
    )
    adapter = scmle.pipeline.modality_lifecycle.Extension(
        extension=extension,
        records=({"x": 1},),
        identity=hashlib.sha256(b"declared-snapshot").hexdigest(),
        callback=lambda: report,
        limitations=("The caller owns validation.",),
    )

    with pytest.raises(ValueError, match="hash does not match"):
        adapter.curate()


def test_extension_curation_adapter_rejects_non_digest_identity():
    """The dataset identity must be the SHA-256 digest the card records.

    A free-text identity used to pass construction and fail later, inside
    the dataset card, after the curation callback had run.
    """
    extension = modalities.Bespoke("acme/point-cloud")
    with pytest.raises(ValueError, match="SHA-256 hex digest"):
        scmle.pipeline.modality_lifecycle.Extension(
            extension=extension,
            records=({"x": 1},),
            identity="sha256-of-the-immutable-snapshot",
            callback=lambda: None,
            limitations=("The caller owns validation.",),
        )


def test_extension_curation_adapter_accepts_empty_raw_snapshot(tmp_path):
    """Empty snapshots remain valid curation evidence without modelling.

    Also enforces website/src/pages/docs/extensions.astro:155.
    """
    extension = modalities.Bespoke("acme/empty-stream")
    dataset_hash = hashlib.sha256(b"empty-snapshot").hexdigest()
    adapter = scmle.pipeline.modality_lifecycle.Extension(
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

    result = scmle.api.project.Curator(
        adapter,
        "test-signing-key",
        directory=tmp_path / "empty-curation",
    ).run()

    assert result.samples == 0
    assert result.curation["profile"]["empty"] is True
