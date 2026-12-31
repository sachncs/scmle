"""Training, evaluation and performance sensitivity."""

import numpy
import pandas
import pytest
from sklearn import ensemble
from sklearn import linear_model
from sklearn import metrics
from sklearn import tree

from scmle.evaluation import sensitivity


class TestSensitivity:
    """The sensitivity tests."""

    @staticmethod
    def data(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        target = pandas.Series(
            (frame.a + 0.5 * frame.b + rng.normal(0, 0.8, rows) > 0).astype(int)
        )
        return frame, target

    @staticmethod
    def auc(model, features, target):
        return metrics.roc_auc_score(
            target, model.predict_proba(features)[:, 1]
        )

    def test_a_deterministic_model_has_no_seed_sensitivity_but_does_resample(
        self,
    ):
        features, target = self.data()

        by_seed, by_resample = sensitivity.Trials(
            build=linear_model.LogisticRegression,
            features=features,
            target=target,
            scorer=self.auc,
            repeats=6,
        ).variability()

        assert by_seed.std == pytest.approx(0.0, abs=1e-12)
        assert by_resample.std > 0.0

    def test_a_random_model_moves_with_its_seed(self):
        features, target = self.data()

        by_seed = sensitivity.Trials(
            build=lambda: ensemble.RandomForestClassifier(n_estimators=10),
            features=features,
            target=target,
            scorer=self.auc,
            repeats=6,
        ).variability()[0]

        assert by_seed.std > 0.0

    def test_the_split_alone_moves_the_score(self):
        features, target = self.data(200)

        spread = sensitivity.Trials(
            build=linear_model.LogisticRegression,
            features=features,
            target=target,
            scorer=self.auc,
            repeats=8,
        ).resplit()

        assert spread.range > 0.01 and len(spread.scores) == 8

    def test_noise_lowers_performance_and_the_slope_says_so(self):
        features, target = self.data(600)
        model = linear_model.LogisticRegression().fit(features, target)

        curve, slope = sensitivity.Jitter(
            model=model, features=features, target=target, scorer=self.auc
        ).curve()

        assert curve[0.0] > curve[1.0] and slope < 0

    def test_the_report_names_the_dominant_source_and_serializes(self):
        features, target = self.data(300)

        report = sensitivity.Sensitivity.analyze(
            sensitivity.Trials(
                build=lambda: tree.DecisionTreeClassifier(max_depth=4),
                features=features,
                target=target,
                scorer=self.auc,
                repeats=6,
            )
        )

        assert report.dominant() in {"seed", "resample", "split"}
        assert set(report.encode()) == {
            "seed",
            "resample",
            "split",
            "noise",
            "decay",
        }

    def test_too_few_rows_are_refused(self):
        features, target = self.data(20)
        with pytest.raises(ValueError, match="rows"):
            sensitivity.Sensitivity.analyze(
                sensitivity.Trials(
                    build=linear_model.LogisticRegression,
                    features=features,
                    target=target,
                    scorer=self.auc,
                )
            )

    def test_noise_on_a_single_row_column_leaves_it_finite(self):
        frame = pandas.DataFrame({"a": [1.0]})
        out = sensitivity.Jitter.noisy(frame, 0.5, numpy.random.default_rng(0))
        assert numpy.isfinite(out["a"]).all()
