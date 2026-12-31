"""Nested validation, prevalence notes and the equal-class warning."""

import numpy
import pandas
import support

from scmle.contracts import tasks


class TestEvaluationExtras:
    """The evaluation extras tests."""

    @staticmethod
    def frame(rows=600, seed=0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        data["y"] = (data.a + rng.normal(0, 0.8, rows) > 0).astype(int)
        return data

    def test_nested_validation_reports_the_optimism_of_the_winning_score(
        self, tmp_path
    ):
        result = support.make_project(
            self.frame(),
            "y",
            budget=300,
            directory=tmp_path,
            selection=tasks.Selection(nested=True),
        ).run()

        nested = result.evaluation["nested"]
        assert nested["folds"] >= 2 and nested["configurations"] >= 2
        assert (
            "optimism_natural" in nested and 0.4 < nested["mean_natural"] <= 1.0
        )

    def test_nested_validation_is_off_unless_asked(self, tmp_path):
        result = support.make_project(
            self.frame(), "y", budget=300, directory=tmp_path
        ).run()

        assert result.evaluation["nested"] is None
        assert result.evaluation["prevalence"]["natural"]

    def test_perfectly_equal_classes_get_a_down_sampling_warning(
        self, tmp_path
    ):
        data = self.frame(400)
        data["y"] = numpy.tile([0, 1], 200)

        result = support.make_project(
            data, "y", budget=300, directory=tmp_path
        ).run()

        assert any(
            "exactly 160 rows" in finding for finding in result.profile.quality
        )

    def test_the_bias_variance_report_names_the_dominant_error(self, tmp_path):
        rng = numpy.random.default_rng(2)
        data = pandas.DataFrame({"x": rng.uniform(-3, 3, 800)})
        data["y"] = numpy.sin(2 * data.x) + rng.normal(0, 0.3, 800)

        result = support.make_project(
            data,
            "y",
            task="regression",
            budget=300,
            directory=tmp_path,
            selection=tasks.Selection(replicates=15),
        ).run()

        report = result.evaluation["decomposition"]
        assert report["kind"] == "squared_error" and report["replicates"] == 15
        assert report["verdict"] in {
            "bias-dominated",
            "variance-dominated",
            "balanced",
        }
        assert report["advice"]

    def test_the_bias_variance_report_is_off_by_default(self, tmp_path):
        result = support.make_project(
            self.frame(), "y", budget=300, directory=tmp_path
        ).run()

        assert result.evaluation["decomposition"] is None

    def test_the_sensitivity_report_separates_training_split_and_noise(
        self, tmp_path
    ):
        result = support.make_project(
            self.frame(),
            "y",
            budget=300,
            directory=tmp_path,
            selection=tasks.Selection(repeats=4),
        ).run()

        report = result.evaluation["sensitivity"]
        assert report["dominant"] in {"seed", "resample", "split"}
        assert len(report["split"]["scores"]) == 4
        assert report["noise"]["0.0"] >= report["noise"]["1.0"]
        assert report["decay"] <= 0.0

    def test_the_sensitivity_report_is_off_by_default(self, tmp_path):
        result = support.make_project(
            self.frame(), "y", budget=300, directory=tmp_path
        ).run()

        assert result.evaluation["sensitivity"] is None
