"""Parity of the kinds path with the deleted modality lifecycle (plan 1.J).

Covers two of the seven gaps the lifecycle's deletion had to close:
training from an in-memory `Preparer` on the shared engine, and the
experimental opt-in `project.Modality` shares with `non_tabular.Modeler`.
"""

import numpy
import pytest

import scmle.api.project
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import modalities
import scmle.data.modalities.document
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import rows
from scmle.pipeline.kinds.preparers import document
from tests import budget

# `Modality.train`'s default budget; a loaded machine may need the larger one
# an honest refusal names (`tests.budget.attempt`).
TRAIN_SECONDS = 60


class TestLifecycleParity:
    """The lifecycle parity tests."""

    @staticmethod
    def corpus(size: int = 40) -> scmle.data.modalities.document.Dataset:
        """A labelled two-class corpus whose classes differ in length."""
        return scmle.data.modalities.document.Dataset(
            samples=tuple(
                scmle.data.modalities.document.Sample(
                    identifier=f"doc-{index}",
                    content=("alpha signal " if index % 2 else "beta signal ")
                    * (index % 7 + 2 + 6 * (index % 2)),
                    label="alpha" if index % 2 else "beta",
                )
                for index in range(size)
            )
        )

    def test_modality_project_refuses_without_the_experimental_opt_in(
        self, tmp_path
    ):
        """`project.Modality` needs the opt-in `non_tabular.Modeler` needs."""
        with pytest.raises(capabilities.UnsupportedError) as caught:
            scmle.api.project.Modality(
                document.Document(self.corpus()),
                "key",
                directory=tmp_path,
            )
        assert "experimental_opt_in=True" in str(caught.value)
        assert caught.value.details["modality"] == "document"
        with pytest.raises(errors.KindError, match="experimental_opt_in"):
            scmle.api.project.Modality(
                document.Document(self.corpus()),
                "key",
                directory=tmp_path,
                experimental_opt_in=1,  # type: ignore[arg-type]
            )

    def test_tabulate_gives_one_row_per_sample_with_label_and_cohort(self):
        """The preparer's features, labels and cohorts become table rows."""
        adapter = document.Document(self.corpus(10))
        batch = adapter.features(adapter.samples)

        frame = prepared.Table.tabulate(adapter).frame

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

    def test_tabulate_refuses_a_feature_named_like_a_reserved_column(self):
        """A feature cannot shadow the label or the cohort column."""

        class Shadowing(document.Document):
            def features(self, samples):
                batch = super().features(samples)
                return prepared.Batch(
                    sample_ids=batch.sample_ids,
                    feature_names=(rows.KEY, *batch.feature_names[1:]),
                    values=batch.values,
                )

        with pytest.raises(errors.InputError, match="reserved"):
            prepared.Table.tabulate(Shadowing(self.corpus(6)))

    def test_a_modality_without_a_kind_is_refused_by_name(self):
        """A caller's extension has no registered kind, so it cannot train."""
        extension = modalities.Bespoke(name="acme/point-cloud")
        with pytest.raises(capabilities.UnsupportedError) as caught:
            prepared.Preparer.resolve(extension.value)
        assert caught.value.details["modality"] == "extension:acme/point-cloud"
        assert "text" in caught.value.details["kinds"]

    def test_admit_lists_experimental_candidates_for_the_label_task(self):
        """The opt-in lists every standalone candidate serving the task."""
        table = prepared.Table.tabulate(document.Document(self.corpus(10)))

        models = table.admit()

        assert models.experimental
        assert models.experimental == sorted(models.experimental)

    def test_preparer_trains_on_the_shared_engine(self, tmp_path):
        """An in-memory preparer trains through the kinds path, cohorts held."""
        project = scmle.api.project.Modality(
            document.Document(self.corpus(80)),
            "key",
            directory=tmp_path / "run",
            experimental_opt_in=True,
        )

        run, ignored = budget.Budget.attempt(
            lambda seconds: project.train(budget=seconds), TRAIN_SECONDS
        )

        assert run.evaluation["task"] == "binary_classification"
        assert run.evaluation["metrics"]
        assert rows.KEY not in run.profile.plan.numeric
        assert prepared.TARGET not in run.profile.plan.numeric
