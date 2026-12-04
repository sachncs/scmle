"""Parity of the kinds path with the modality lifecycle (plan item 1.J).

Covers two of the seven gaps the last wave found: training from an
in-memory `Preparer` on the shared engine, and the experimental opt-in on
`project.Modality` that `non_tabular.Modeler` already has.
"""

import numpy
import pytest

import scmle.api.non_tabular
import scmle.api.project
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import document
from scmle.pipeline import modality_lifecycle
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import rows


def corpus(size: int = 40) -> document.Dataset:
    """A labelled two-class corpus whose classes differ in length."""
    return document.Dataset(
        tuple(
            document.Sample(
                identifier=f"doc-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * (index % 7 + 2 + 6 * (index % 2)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(size)
        )
    )


def test_modality_project_refuses_without_the_experimental_opt_in(tmp_path):
    """`project.Modality` needs the opt-in `non_tabular.Modeler` needs."""
    with pytest.raises(scmle.api.non_tabular.UnsupportedError) as caught:
        scmle.api.project.Modality(
            modality_lifecycle.Document(corpus()),
            "key",
            directory=tmp_path,
        )
    assert "experimental_opt_in=True" in str(caught.value)
    assert caught.value.details["modality"] == "document"
    with pytest.raises(errors.KindError, match="experimental_opt_in"):
        scmle.api.project.Modality(
            modality_lifecycle.Document(corpus()),
            "key",
            directory=tmp_path,
            experimental_opt_in=1,  # type: ignore[arg-type]
        )


def test_tabulate_gives_one_row_per_sample_with_label_and_cohort():
    """The preparer's features, labels and cohorts become table rows."""
    adapter = modality_lifecycle.Document(corpus(10))
    batch = adapter.features(adapter.samples)

    frame = prepared.tabulate(adapter)

    assert list(frame.columns) == [
        *batch.feature_names,
        prepared.TARGET,
        rows.KEY,
    ]
    numpy.testing.assert_array_equal(
        frame[list(batch.feature_names)].to_numpy(), batch.values
    )
    assert tuple(frame[prepared.TARGET]) == adapter.labels(adapter.samples)
    assert tuple(frame[rows.KEY]) == adapter.cohorts(adapter.samples)


def test_tabulate_refuses_a_feature_named_like_a_reserved_column():
    """A feature cannot shadow the label or the cohort column."""

    class Shadowing(modality_lifecycle.Document):
        def features(self, samples):
            batch = super().features(samples)
            return modality_lifecycle.Batch(
                batch.sample_ids,
                (rows.KEY, *batch.feature_names[1:]),
                batch.values,
            )

    with pytest.raises(errors.InputError, match="reserved"):
        prepared.tabulate(Shadowing(corpus(6)))


def test_a_modality_without_a_kind_is_refused_by_name():
    """A caller's extension has no registered kind, so it cannot train."""
    extension = modalities.Bespoke("acme/point-cloud")
    with pytest.raises(capabilities.UnsupportedError) as caught:
        prepared.resolve(modalities.serialise(extension))
    assert caught.value.details["modality"] == "extension:acme/point-cloud"
    assert "text" in caught.value.details["kinds"]


def test_admit_lists_experimental_candidates_for_the_label_task():
    """The opt-in lists every standalone candidate serving the task."""
    frame = prepared.tabulate(modality_lifecycle.Document(corpus(10)))

    models = prepared.admit(frame)

    assert models.experimental
    assert models.experimental == sorted(models.experimental)


def test_preparer_trains_on_the_shared_engine(tmp_path):
    """An in-memory preparer trains through the kinds path, cohorts held."""
    project = scmle.api.project.Modality(
        modality_lifecycle.Document(corpus(80)),
        "key",
        directory=tmp_path / "run",
        experimental_opt_in=True,
    )

    run = project.train()

    assert run.evaluation["task"] == "binary_classification"
    assert run.evaluation["metrics"]
    assert rows.KEY not in run.profile.plan.numeric
    assert prepared.TARGET not in run.profile.plan.numeric
