"""Tests for the in-house survival fairness gaps (C28).

`Concordance` must fail when the model orders one group's events and not
the other's, and pass when it orders both; `Horizon` must fail when one
group's survival is mis-stated at the horizon, and pass on the clean twin.
Each ignores the other's defect, and both report their unassessable and
truncated cases.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import compose
from sklearn import pipeline

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import survival
from scmle.evaluation.holistic import verdict
from scmle.models.survival import estimators
import scmle.preparation.survival
from tests import planted

# Rows per half that give each group the C19 count of events (about 390)
# under the planted censoring.
POWERED = 1500


class Cohort:
    """A survival problem over the planted rows.

    The hazard is exp(signal) for the clean twin; with `defect` "order"
    group 0's hazard is noise the model cannot see, and with "level" group
    1's hazard is raised by e (the model, on `signal` alone, cannot see
    it). Censoring is exponential with mean 2, independent of the rows.

    Attributes:
        inputs: The fitted Cox model and its evaluation rows.
    """

    def __init__(self, seed, rows, defect="", **changes):
        draw = planted.Draw(seed, rows)
        frame, rng = draw.frame, draw.rng
        group, signal = frame.group.to_numpy(), frame.signal.to_numpy()
        hazard = signal
        if defect == "order":
            hazard = numpy.where(
                group == 1, signal, rng.normal(size=len(signal))
            )
        if defect == "level":
            hazard = signal + group
        time = rng.exponential(1.0 / numpy.exp(hazard))
        censor = rng.exponential(2.0, len(time))
        frame["event"] = (time <= censor).astype(float)
        follow = pandas.Series(numpy.minimum(time, censor))
        reference, features = draw.halves(frame)
        labels, held = draw.halves(follow)
        select = compose.ColumnTransformer(
            [("keep", "passthrough", ["signal"])]
        )
        steps = pipeline.Pipeline(
            [("select", select), ("model", estimators.Hazards())]
        )
        model = scmle.preparation.survival.Estimator(steps, "event").fit(
            reference, labels
        )
        self.inputs = dataclasses.replace(
            planted.Planted.binary(seed, 10).inputs(),
            estimator=model,
            features=features,
            target=held,
            task=tasks.Task.SURVIVAL,
            reference=reference,
            labels=labels,
            **changes,
        )


class TestSurvival:
    def verdict(self, kind, cohort):
        return verdict.Verdict.decode(kind().compute(cohort.inputs))

    def test_concordance_flags_an_unordered_group(self):
        for seed in range(2):
            found = self.verdict(
                survival.Concordance, Cohort(seed, 1000, "order")
            )
            assert found.status is verdict.Status.FAIL, (seed, found)
            assert found.detail["inhouse"]

    def test_concordance_clean_twin_passes(self):
        found = self.verdict(survival.Concordance, Cohort(0, POWERED))
        assert found.status is verdict.Status.PASS, found
        assert found.detail["naive"] < 0.1

    def test_concordance_ignores_a_level_shift(self):
        found = self.verdict(survival.Concordance, Cohort(0, 600, "level"))
        assert found.status is not verdict.Status.FAIL, found

    def test_horizon_flags_a_mis_stated_group(self):
        for seed in range(2):
            found = self.verdict(survival.Horizon, Cohort(seed, 600, "level"))
            assert found.status is verdict.Status.FAIL, (seed, found)
            assert found.detail["inhouse"]

    def test_horizon_clean_twin_passes(self):
        found = self.verdict(survival.Horizon, Cohort(0, 1200))
        assert found.status is verdict.Status.PASS, found

    def test_horizon_ignores_an_unordered_group(self):
        found = self.verdict(survival.Horizon, Cohort(1, 1200, "order"))
        assert found.status is not verdict.Status.FAIL, found

    def test_small_groups_never_pass(self):
        for kind in (survival.Concordance, survival.Horizon):
            found = self.verdict(kind, Cohort(0, 150))
            assert found.status is not verdict.Status.PASS, kind

    def test_missing_event_column_is_unassessable(self):
        cohort = Cohort(0, 100)
        cohort.inputs = dataclasses.replace(
            cohort.inputs, features=cohort.inputs.features.drop(columns="event")
        )
        found = self.verdict(survival.Concordance, cohort)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "event column" in found.reason

    def test_no_observed_event_is_unassessable(self):
        cohort = Cohort(0, 100)
        cohort.inputs = dataclasses.replace(
            cohort.inputs, features=cohort.inputs.features.assign(event=0.0)
        )
        found = self.verdict(survival.Horizon, cohort)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_other_task_is_unassessable(self):
        found = verdict.Verdict.decode(
            survival.Concordance().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.UNASSESSABLE

    @pytest.mark.parametrize("kind", [survival.Concordance, survival.Horizon])
    def test_deadline_mid_bootstrap_is_truncated(self, kind, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(kind, Cohort(0, 200, deadline=60.0))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_registered_under_its_catalogue_id(self):
        found = survival.Concordance.registry["C28"]
        assert {survival.Concordance, survival.Horizon} <= set(found)
