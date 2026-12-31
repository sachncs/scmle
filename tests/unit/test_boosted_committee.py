"""The boosted classifier averages seeds whose stopping rows differ (C4).

A single histogram-boosting fit stops on one random tenth of its rows, so
its test ROC AUC moves with the seed (sd 0.003 to 0.012 on the binary
validation tasks of `benchmarks.evidence.quality`). Averaging `MEMBERS`
fits that stop on different tenths removes most of that variance.
"""

import numpy
import pandas
import pytest
from sklearn import metrics

from scmle.contracts import tasks
from scmle.models.sklearn import adapters
from scmle.models.sklearn import classical


class TestBoostedCommittee:
    """The boosted committee tests."""

    @staticmethod
    def noisy(
        rows: int, seed: int = 0
    ) -> tuple[pandas.DataFrame, numpy.ndarray]:
        """A binary table with weak signal, where the stopping point is noisy."""
        generator = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            generator.normal(size=(rows, 6)), columns=list("abcdef")
        )
        score = frame["a"] + 0.5 * frame["b"] * frame["c"]
        labels = (score + generator.normal(scale=2.0, size=rows) > 1.0).astype(
            int
        )
        return frame, labels.to_numpy()

    def test_a_small_table_fits_a_committee_with_distinct_stopping_seeds(self):
        frame, labels = self.noisy(600)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)

        model.fit(frame, labels)

        assert len(model.members_) == classical.MEMBERS - 1
        seeds = [model.random_state, *(m.random_state for m in model.members_)]
        assert len(set(seeds)) == classical.MEMBERS
        assert all(not m.members_ for m in model.members_)

    def test_the_committee_predicts_the_mean_of_its_members(self):
        frame, labels = self.noisy(600)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)
        model.fit(frame, labels)

        singles = [m.predict_proba(frame) for m in model.members_]
        first = classical.Boosted.estimate(model, frame)
        expected = numpy.mean([first, *singles], axis=0)

        assert numpy.allclose(model.predict_proba(frame), expected)
        assert list(model.predict(frame)) == list(
            model.classes_[expected.argmax(axis=1)]
        )

    def test_averaging_never_raises_the_log_loss_of_its_members(self):
        # Log loss is convex in the probabilities (Jensen's inequality).
        frame, labels = self.noisy(800, seed=1)
        test, truth = self.noisy(800, seed=2)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 3)
        model.fit(frame, labels)

        members = [
            classical.Boosted.estimate(model, test),
            *(m.predict_proba(test) for m in model.members_),
        ]
        each = [metrics.log_loss(truth, p) for p in members]

        assert metrics.log_loss(truth, model.predict_proba(test)) <= max(each)
        assert metrics.log_loss(truth, model.predict_proba(test)) <= (
            numpy.mean(each) + 1e-12
        )

    def test_a_large_table_fits_one_model(self):
        frame, labels = self.noisy(classical.COMMITTEE_ROWS + 1)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 0)

        model.fit(frame, labels)

        assert model.members_ == []

    def test_a_fit_without_a_stopping_split_fits_one_model(self):
        # Without held-out stopping rows the seed changes nothing.
        frame, labels = self.noisy(600)
        model = adapters.HIST_GRADIENT_BOOSTING.build(
            tasks.Task.BINARY, 0, {"early_stopping": False}
        )

        model.fit(frame, labels)

        assert model.members_ == []

    def test_a_bundle_pickled_before_committees_still_predicts(self):
        frame, labels = self.noisy(300)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 0)
        model.fit(frame, labels)
        del model.members_

        assert model.predict_proba(frame).shape == (len(frame), 2)

    @pytest.mark.parametrize("seed", [None, 2**32 - 1])
    def test_member_seeds_stay_valid(self, seed):
        frame, labels = self.noisy(300)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 0)
        model.set_params(random_state=seed)

        model.fit(frame, labels)

        assert len(model.members_) == classical.MEMBERS - 1

    def test_the_stock_roc_auc_scorer_scores_the_committee(self):
        # scikit-learn's roc_auc and average_precision scorers prefer
        # decision_function, so it must rank rows as the committee does.
        frame, labels = self.noisy(600)
        test, truth = self.noisy(600, seed=5)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)
        model.fit(frame, labels)

        shipped = metrics.roc_auc_score(truth, model.predict_proba(test)[:, 1])

        assert metrics.get_scorer("roc_auc")(
            model, test, truth
        ) == pytest.approx(shipped)
        assert metrics.get_scorer("average_precision")(
            model, test, truth
        ) == pytest.approx(
            metrics.average_precision_score(
                truth, model.predict_proba(test)[:, 1]
            )
        )

    def test_the_raw_score_is_the_log_odds_of_the_committee(self):
        frame, labels = self.noisy(600)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)
        model.fit(frame, labels)

        probabilities = model.predict_proba(frame)
        expected = numpy.log(probabilities[:, 1]) - numpy.log(
            probabilities[:, 0]
        )

        assert numpy.allclose(model.decision_function(frame), expected)

    def test_the_multiclass_raw_score_softmaxes_to_the_committee(self):
        generator = numpy.random.default_rng(4)
        frame = pandas.DataFrame(
            generator.normal(size=(600, 4)), columns=list("abcd")
        )
        labels = numpy.digitize(
            frame["a"] + generator.normal(scale=1.5, size=600), [-0.5, 0.5]
        )
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.MULTICLASS, 2)
        model.fit(frame, labels)
        assert model.members_

        raw = model.decision_function(frame)
        soft = numpy.exp(raw - raw.max(axis=1, keepdims=True))
        soft /= soft.sum(axis=1, keepdims=True)

        assert raw.shape == (600, 3)
        assert numpy.allclose(soft, model.predict_proba(frame))

    def test_a_single_fit_keeps_the_stock_raw_score(self):
        frame, labels = self.noisy(12_000)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)
        model.fit(frame, labels)

        assert not model.members_
        assert numpy.array_equal(
            model.decision_function(frame),
            classical.ensemble.HistGradientBoostingClassifier.decision_function(
                model, frame
            ),
        )
