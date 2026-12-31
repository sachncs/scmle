"""Time-to-event modelling with right-censored rows."""

import numpy
import pandas
import pytest
import support

import scmle.artifacts.bundle
from scmle.contracts import errors


class TestSurvival:
    """The survival tests."""

    @staticmethod
    def censored_frame(rows=1200, seed=0):
        rng = numpy.random.default_rng(seed)
        x1 = rng.normal(size=rows)
        x2 = rng.normal(size=rows)
        noise = rng.normal(size=rows)
        rate = numpy.exp(1.0 * x1 - 0.7 * x2)
        happens = rng.exponential(1 / rate)
        stops = rng.exponential(1.5, rows)
        return pandas.DataFrame(
            {
                "x1": x1,
                "x2": x2,
                "noise": noise,
                "time": numpy.minimum(happens, stops),
                "event": (happens <= stops).astype(int),
            }
        )

    @staticmethod
    def run(tmp_path, frame, **kwargs):
        return support.make_project(
            frame,
            "time",
            task="survival",
            event="event",
            budget=300,
            directory=tmp_path,
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return self.run(
            tmp_path_factory.mktemp("survival"), self.censored_frame()
        )

    def test_the_selected_model_orders_risk_well_beyond_chance(self, result):
        assert result.evaluation["metrics"]["c_index"] > 0.7
        baseline = next(t for t in result.trials if t.model == "dummy")
        assert baseline.score == pytest.approx(0.5)

    def test_the_event_column_is_never_a_feature(self, result):
        assert "event" not in result.bundle.features
        assert "time" not in result.bundle.features

    def test_risk_scores_rise_with_the_true_hazard(self, result):
        rows = pandas.DataFrame(
            {"x1": [-2.0, 2.0], "x2": [0.0, 0.0], "noise": [0.0, 0.0]}
        )

        low, high = result.bundle.predict(rows)

        assert high > low

    def test_survival_curves_fall_over_time_and_start_near_one(self, result):
        rows = pandas.DataFrame(
            {"x1": [-1.0, 1.0], "x2": [0.0, 0.0], "noise": [0.0, 0.0]}
        )

        curves = result.bundle.predict_survival(rows, [0.05, 0.5, 2.0])

        assert curves.shape == (2, 3)
        assert (numpy.diff(curves, axis=1) <= 1e-9).all()
        assert (curves[:, 0] > 0.8).all()
        assert curves[0, 1] > curves[1, 1]  # lower hazard survives longer

    def test_survival_needs_an_event_column(self, tmp_path):
        with pytest.raises(ValueError, match=r"data\.event"):
            support.make_project(
                self.censored_frame(100),
                "time",
                task="survival",
                directory=tmp_path,
            )

    def test_too_few_events_are_refused(self, tmp_path):
        frame = self.censored_frame()
        frame["event"] = 0
        frame.loc[:3, "event"] = 1

        with pytest.raises(errors.BlockedError, match="event"):
            self.run(tmp_path, frame)

    def test_curves_survive_saving_and_loading(self, result, tmp_path):
        rows = pandas.DataFrame(
            {"x1": [-1.0, 1.0], "x2": [0.0, 0.0], "noise": [0.0, 0.0]}
        )
        expected = result.bundle.predict_survival(rows, [0.1, 1.0])

        result.bundle.save(tmp_path / "copy")
        loaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "copy", trusted=True
        )

        numpy.testing.assert_allclose(
            loaded.predict_survival(rows, [0.1, 1.0]), expected
        )

    def test_other_tasks_refuse_survival_curves(self, tmp_path):
        frame = self.censored_frame(300)
        frame["target"] = (frame.x1 > 0).astype(int)
        classified = support.make_project(
            frame.drop(columns=["time", "event"]),
            "target",
            budget=300,
            directory=tmp_path,
        ).run()

        with pytest.raises(errors.ArtifactError, match="not a survival"):
            classified.bundle.predict_survival(
                frame[["x1", "x2", "noise"]], [1.0]
            )

    def test_survival_works_with_a_weight_column(self, tmp_path):
        frame = self.censored_frame(800)
        frame["w"] = numpy.random.default_rng(2).uniform(0.5, 2.0, len(frame))

        result = self.run(tmp_path, frame, weight="w")

        assert result.evaluation["metrics"]["c_index"] > 0.65
        assert "w" not in result.bundle.features

    def test_time_dependent_metrics_are_reported_on_the_locked_rows(
        self, result
    ):
        metrics = result.evaluation["metrics"]

        assert {"c_index", "ibs", "td_auc"} <= set(metrics)
        assert metrics["td_auc"] > 0.65
        assert 0.0 < metrics["ibs"] < 0.25

    def test_the_selected_model_has_a_lower_brier_score_than_kaplan_meier(
        self, result
    ):
        from scmle.evaluation import survival
        from scmle.models.survival import estimators

        train = self.censored_frame(1200, seed=0)
        fresh = self.censored_frame(1500, seed=5)
        baseline = estimators.Marginal().fit(
            train[["x1"]], train.time, train.event
        )
        censored = survival.Censored(
            duration=fresh.time.to_numpy(), event=fresh.event.to_numpy()
        )
        times = censored.horizons()
        features = fresh[["x1", "x2", "noise"]]

        model_curves = result.bundle.predict_survival(features, times)
        base_curves = baseline.predict_survival(features, times)

        def score(curves):
            return censored.brier(curves, times)

        assert score(model_curves) < score(base_curves)
