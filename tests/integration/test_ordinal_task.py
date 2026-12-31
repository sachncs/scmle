"""Ordered labels are modelled, scored and predicted as ordered labels."""

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors

ORDER = ["low", "medium", "high", "extreme"]


class TestOrdinalTask:
    """The ordinal task tests."""

    @staticmethod
    def frame(rows=1200, seed=0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        latent = 1.5 * data.a - data.b + rng.logistic(size=rows)
        cuts = numpy.quantile(latent, [0.25, 0.5, 0.75])
        data["level"] = numpy.array(ORDER)[numpy.searchsorted(cuts, latent)]
        return data

    @staticmethod
    def run(tmp_path, data, **kwargs):
        kwargs.setdefault("order", ORDER)
        return support.make_project(
            data,
            "level",
            task="ordinal",
            budget=300,
            directory=tmp_path,
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return self.run(tmp_path_factory.mktemp("ordinal"), self.frame())

    def test_the_model_beats_the_median_baseline_on_agreement(self, result):
        assert result.evaluation["metrics"]["qwk"] > 0.4
        baseline = next(t for t in result.trials if t.model == "dummy")
        assert baseline.score < 0.1

    def test_predictions_are_the_users_labels_in_the_stated_order(self, result):
        rows = pandas.DataFrame({"a": [-3.0, 3.0], "b": [0.0, 0.0]})

        low, high = result.bundle.predict(rows)

        assert low in ORDER and high in ORDER
        assert ORDER.index(low) < ORDER.index(high)
        assert list(result.bundle.classes) == ORDER

    def test_probabilities_follow_the_label_order(self, result):
        probabilities = result.bundle.predict_proba(
            pandas.DataFrame({"a": [-3.0, 3.0], "b": [0.0, 0.0]})
        )

        assert probabilities.shape == (2, 4)
        assert probabilities[0].argmax() < probabilities[1].argmax()

    def test_an_order_that_omits_a_present_label_is_refused(self, tmp_path):
        with pytest.raises(errors.BlockedError, match="omits"):
            self.run(tmp_path, self.frame(), order=["low", "medium", "high"])

    def test_an_order_that_lists_an_absent_label_is_refused(self, tmp_path):
        with pytest.raises(errors.BlockedError, match="no rows"):
            self.run(tmp_path, self.frame(), order=[*ORDER, "never"])

    def test_ordinal_needs_an_order_and_other_tasks_forbid_one(self, tmp_path):
        with pytest.raises(ValueError, match=r"data\.order\b"):
            support.make_project(
                self.frame(), "level", task="ordinal", directory=tmp_path
            )
        with pytest.raises(ValueError, match=r"data\.order\b"):
            support.make_project(
                self.frame(),
                "level",
                task="multiclass_classification",
                order=ORDER,
                directory=tmp_path,
            )

    def test_ordinal_modelling_misses_by_fewer_levels_than_plain_classes(
        self, result, tmp_path
    ):
        plain = support.make_project(
            self.frame(),
            "level",
            task="multiclass_classification",
            budget=300,
            directory=tmp_path,
        ).run()
        fresh = self.frame(3000, seed=9)
        truth = fresh.level.map(ORDER.index).to_numpy()
        features = fresh[["a", "b"]]

        ordinal_guess = pandas.Series(result.bundle.predict(features)).map(
            ORDER.index
        )
        plain_guess = pandas.Series(plain.bundle.predict(features)).map(
            ORDER.index
        )

        ordinal_error = numpy.abs(truth - ordinal_guess.to_numpy()).mean()
        plain_error = numpy.abs(truth - plain_guess.to_numpy()).mean()
        assert ordinal_error < plain_error
