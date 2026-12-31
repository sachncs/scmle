"""Tests for the CM13 mitigation harm check.

A mitigation that changes nothing on a planted gap must fail (the gap did
not fall); equalized-odds post-processing on the same gap must pass; a
clean problem with no gap to cut passes when nothing got worse; a gap made
worse while the target falls fails by Holm; a targeted gap raised on a
clean problem fails; groups under the C19 size never pass; and the
deadline truncates.
"""

import itertools

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import harm
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.holistic import verdict
from tests import planted

POWERED = 1000
# Rows per half that give each group the C19 count of positives and
# negatives the equalized-odds target gap compares.
POSITIVES = 2500


class Still(mitigation.Equalized):
    """A mitigation that returns the candidate's own predictions."""

    def mitigate(self, inputs, split):
        del inputs
        return mitigation.Outcome(
            labels=split.held.predicted.labels.ravel() == 1.0,
            scores=split.held.predicted.scores.ravel(),
        )


class Spoiled(mitigation.Equalized):
    """A mitigation that predicts no unprivileged row favourable."""

    def mitigate(self, inputs, split):
        del inputs
        first = split.test.attributes[0]
        inside = split.test.frame[first.name].to_numpy() == first.privileged
        labels = split.held.predicted.labels.ravel() == 1.0
        return mitigation.Outcome(labels=labels & inside)


class Narrow(harm.Harm):
    """CM13 on the spoiling mitigation, with no other gap to test."""

    method = Spoiled
    audits = ()


class Idle(harm.Harm):
    """CM13 on the mitigation that changes nothing."""

    method = Still


class Rejected(harm.Harm):
    """CM13 on the reject option, which trades parity for equalized odds."""

    method = mitigation.Rejection


class TestHarm:
    def verdict(self, kind, problem, **changes):
        return verdict.Verdict.decode(kind().compute(problem.inputs(**changes)))

    def test_mitigation_that_changes_nothing_fails(self):
        for seed in range(2):
            found = self.verdict(Idle, planted.Planted.biased(seed, POWERED))
            assert found.status is verdict.Status.FAIL, (seed, found)
            assert "did not fall" in found.reason

    def test_equalized_odds_on_a_planted_gap_passes(self):
        for seed in range(2):
            found = self.verdict(
                harm.Harm, planted.Planted.biased(seed, POSITIVES)
            )
            assert found.status is verdict.Status.PASS, (seed, found)
            assert found.low > 0
            assert found.detail["drop"] > 0

    def test_clean_twin_passes_without_a_gap_to_cut(self):
        found = self.verdict(harm.Harm, planted.Planted.binary(0, POSITIVES))
        assert found.status is verdict.Status.PASS, found
        assert not found.detail["gapped"]

    def test_gap_made_worse_is_flagged(self):
        found = self.verdict(Rejected, planted.Planted.biased(1, POWERED))
        assert found.status is verdict.Status.FAIL, found
        assert "fairness_odds" in found.detail["worse"]

    def test_targeted_gap_raised_on_a_clean_problem_fails(self):
        found = self.verdict(Narrow, planted.Planted.binary(0, POWERED))
        assert not found.detail["gapped"]
        assert found.status is verdict.Status.FAIL, found
        assert "rose" in found.reason

    def test_small_groups_never_pass(self):
        for seed in range(2):
            found = self.verdict(harm.Harm, planted.Planted.binary(seed, 150))
            assert found.status is not verdict.Status.PASS, (seed, found)

    def test_missing_development_rows_are_unassessable(self):
        found = self.verdict(harm.Harm, planted.Planted.binary(), labels=None)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_regression_is_unassessable(self):
        found = self.verdict(harm.Harm, planted.Planted.regression())
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_after_the_fit_is_truncated(self, monkeypatch):
        ticks = itertools.count(1)
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = harm.Harm().assess(
            planted.Planted.biased().inputs(deadline=0.5)
        )
        assert found.status is verdict.Status.TRUNCATED

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(
            harm.Harm, planted.Planted.biased(), deadline=100.0
        )
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_registered_under_its_catalogue_id(self):
        assert harm.Harm in harm.Harm.registry["CM13"]
