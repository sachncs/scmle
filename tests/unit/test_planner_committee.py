"""The boosted committee is priced by its work, not its rows alone (C4).

A committee's extra fits cost time in proportion to rows x columns x class
factor. Limiting it by rows alone gave a wide small table such as
Bioresponse (about 2,000 fold rows x 1,776 columns) four fits per fold, so
its default boosted trial was estimated, and ran, at four times a single
fit inside the trial window of a 60 s run.
"""

import numpy
import pytest

from scmle.contracts import tasks
from scmle.models.sklearn import adapters
from scmle.models.sklearn import classical
from scmle.pipeline import rules
from scmle.runtime import budget


class TestPlannerCommittee:
    """The planner committee tests."""

    @staticmethod
    def table(rows: int, columns: int, seed: int = 0):
        """A binary table whose labels depend weakly on the first column."""
        generator = numpy.random.default_rng(seed)
        features = generator.normal(size=(rows, columns))
        noise = generator.normal(scale=2.0, size=rows)
        return features, (features[:, 0] + noise > 0).astype(int)

    def test_one_fit_is_the_trial_share_of_the_default_boosted_trial(self):
        rows, columns, classes = 1000, 10, 2
        fold = rows * (budget.FOLDS - 1) / budget.FOLDS
        one = budget.Shape(rows=fold, columns=columns, classes=classes).grow()
        assert budget.Shape(
            rows=rows, columns=columns, classes=classes
        ).boosted() == pytest.approx(budget.FOLDS * one)

    def test_a_wide_small_table_is_planned_as_one_fit(self):
        # Bioresponse's development rows and columns: 2,500 x 1,776, binary.
        assert rules.Situation.committee(2500, 1776, 2) == 1

    def test_a_narrow_small_table_is_planned_as_a_committee(self):
        assert rules.Situation.committee(1000, 10, 2) == classical.MEMBERS

    def test_regression_is_planned_as_one_fit(self):
        assert rules.Situation.committee(1000, 10, 0) == 1

    def test_the_committee_limit_follows_the_extra_seconds_of_a_trial(self):
        # The largest work that still convenes a committee spends at most
        # `COMMITTEE_SECONDS` on the extra fits of one trial at the upper rate.
        extra = (classical.MEMBERS - 1) * budget.FOLDS
        rows = 1000
        widest = int(
            classical.COMMITTEE_SECONDS
            / extra
            / budget.Shape(rows=rows, columns=1, classes=2).grow()
        )
        assert classical.Boosted.convene(rows, widest, 2) == classical.MEMBERS
        assert classical.Boosted.convene(rows, widest + 1, 2) == 1

    def test_a_multiclass_table_counts_a_tree_per_class(self):
        rows = 1000
        extra = (classical.MEMBERS - 1) * budget.FOLDS
        widest = int(
            classical.COMMITTEE_SECONDS
            / extra
            / budget.Shape(rows=rows, columns=1, classes=2).grow()
        )
        assert classical.Boosted.convene(rows, widest, 2) == classical.MEMBERS
        assert classical.Boosted.convene(rows, widest, 5) == 1

    def test_a_wide_table_fits_one_model(self):
        features, labels = self.table(400, 400)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)

        model.fit(features, labels)

        assert model.stopped_
        assert model.members_ == []

    def test_a_narrow_table_still_fits_a_committee(self):
        features, labels = self.table(400, 6)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)

        model.fit(features, labels)

        assert len(model.members_) == classical.MEMBERS - 1

    def test_each_member_keeps_its_own_rounds(self):
        # scikit-learn's histogram boosting has no `feature_importances_`; its
        # `n_iter_` is the first fit's, and each member's is on `committee()`.
        features, labels = self.table(400, 6)
        model = adapters.HIST_GRADIENT_BOOSTING.build(tasks.Task.BINARY, 7)

        model.fit(features, labels)

        assert not hasattr(model, "feature_importances_")
        assert model.rounds() == [m.n_iter_ for m in model.committee()]
        assert model.rounds()[0] == model.n_iter_
