"""End-to-end runs on real open datasets (scikit-learn bundled and OpenML)."""

import pytest
import support

from benchmarks import datasets


class TestOpenDatasets:
    """The open datasets tests."""

    @staticmethod
    def run_dataset(dataset, tmp_path):
        frame = dataset.load()
        project = support.make_project(
            frame,
            dataset.target,
            task=dataset.task,
            metric=dataset.metric,
            budget=300,
            directory=tmp_path,
        )
        return frame, project.run()

    @staticmethod
    def by_name(name):
        return next(d for d in datasets.ALL if d.name == name)

    def test_breast_cancer_beats_baseline_and_generalizes(self, tmp_path):
        result = self.run_dataset(self.by_name("breast_cancer"), tmp_path)[1]
        evaluation = result.evaluation
        assert evaluation["task"] == "binary_classification"
        assert evaluation["metrics"]["roc_auc"] > 0.97
        assert evaluation["baseline"] == pytest.approx(0.5)
        assert (
            abs(
                evaluation["metrics"]["roc_auc"]
                - evaluation["selected"]["score"]
            )
            < 0.05
        )

    def test_wine_multiclass(self, tmp_path):
        result = self.run_dataset(self.by_name("wine"), tmp_path)[1]
        assert result.evaluation["task"] == "multiclass_classification"
        assert result.evaluation["metrics"]["accuracy"] > 0.9
        assert result.evaluation["metrics"]["log_loss"] < 0.4

    def test_digits_many_classes(self, tmp_path):
        frame, result = self.run_dataset(self.by_name("digits"), tmp_path)
        assert result.evaluation["metrics"]["accuracy"] > 0.95
        assert (
            result.bundle.predict_proba(frame.drop(columns="target")).shape[1]
            == 10
        )

    def test_diabetes_regression_beats_mean_baseline(self, tmp_path):
        result = self.run_dataset(
            self.by_name("diabetes_progression"), tmp_path
        )[1]
        evaluation = result.evaluation
        assert evaluation["task"] == "regression"
        assert evaluation["selected"]["score"] < 0.85 * evaluation["baseline"]
        assert evaluation["metrics"]["r2"] > 0.3

    def test_openml_credit_german_with_mixed_types(self, tmp_path):
        dataset = self.by_name("credit-g")
        try:
            dataset.load()
        except Exception as error:  # noqa: BLE001 -- no network or OpenML down: any failure means skip
            pytest.skip(f"OpenML unavailable: {error}")
        frame, result = self.run_dataset(dataset, tmp_path)
        assert result.evaluation["metrics"]["roc_auc"] > 0.7
        assert result.profile.plan.categorical
        assert set(result.bundle.predict(frame.drop(columns="class"))) <= {
            "good",
            "bad",
        }

    def test_openml_titanic_leakage_is_flagged(self, tmp_path):
        dataset = self.by_name("titanic")
        try:
            frame = dataset.load()
        except Exception as error:  # noqa: BLE001 -- no network or OpenML down: any failure means skip
            pytest.skip(f"OpenML unavailable: {error}")
        project = support.make_project(
            frame,
            "survived",
            task="classification",
            budget=120,
            directory=tmp_path,
        )
        project.plan()
        findings = " ".join(project.profile.risks)
        assert "'boat'" in findings and "'body'" in findings
