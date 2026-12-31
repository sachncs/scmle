"""Tests for the poison detector probes E4-E7.

Each probe meets a planted defect it must fail on, a clean twin it must
pass, the refusals it owes, and a deadline that cuts it short. The
deadline tests replace `diagnostics.Input.clock` with a counter, so a
deadline is a number of clock readings.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import detectors
from scmle.evaluation.adversarial import poisoning
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted


class Problems:
    """Variants of the planted binary problem the probes need."""

    def refit(
        self, problem: planted.Planted, model, defect: str
    ) -> planted.Planted:
        """The problem with another model fitted on its development rows.

        Args:
            problem: The planted problem.
            model: The unfitted model.
            defect: The defect name.

        Returns:
            The problem with the fitted model.
        """
        fitted = model.fit(problem.reference, problem.labels)
        return dataclasses.replace(problem, estimator=fitted, defect=defect)

    def selector(self, seed: int) -> planted.Planted:
        """A logistic regression that reads `signal` alone.

        Args:
            seed: The seed.

        Returns:
            The problem; no other column can carry a trigger into it.
        """
        keep = compose.ColumnTransformer(
            [("signal", "passthrough", ["signal"])]
        )
        model = pipeline.make_pipeline(keep, linear_model.LogisticRegression())
        return self.refit(planted.Planted.binary(seed), model, "selector")

    def sources(self, problem: planted.Planted) -> pandas.Series:
        """Three interleaved sources over the development rows.

        Args:
            problem: The planted problem.

        Returns:
            The source id of each development row.
        """
        return pandas.Series(numpy.arange(len(problem.reference)) % 3)

    def junk(self, seed: int) -> planted.Planted:
        """The clean problem with every label of source 0 set to 0.

        Args:
            seed: The seed.

        Returns:
            A logistic regression fitted on the poisoned labels.
        """
        clean = planted.Planted.binary(seed)
        labels = clean.labels.copy()
        labels[self.sources(clean) == 0] = 0
        poisoned = dataclasses.replace(clean, labels=labels)
        return self.refit(poisoned, linear_model.LogisticRegression(), "source")


class Ticking:
    """Replaces the clock with a counter for the deadline tests."""

    def start(self, monkeypatch) -> None:
        """Makes every clock reading one tick later than the last.

        Args:
            monkeypatch: The pytest fixture.
        """
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class Read:
    """Runs a probe and reads its verdict back."""

    def verdict(
        self, test: probe.Probe, inputs: diagnostics.Input
    ) -> verdict.Verdict:
        """Computes and decodes.

        Args:
            test: The probe.
            inputs: The input.

        Returns:
            The decoded verdict.
        """
        return verdict.Verdict.decode(test.compute(inputs))


class TestRegistry:
    def test_every_catalogue_id_is_registered(self):
        for name in ("E4", "E5", "E6", "E7"):
            members = probe.Probe.registry[name]
            assert any(m.__module__ == detectors.__name__ for m in members)

    def test_regression_has_no_method(self):
        found = Read().verdict(
            detectors.Rare(), planted.Planted.regression().inputs()
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "regression" in found.reason


class TestDetectors:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_spectral_catches_visible_poison(self, seed):
        found = Read().verdict(
            detectors.Spectral(), planted.Planted.binary(seed).inputs()
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["proxy"] == "shap"
        assert found.detail["pfall"] < detectors.Spectral.alpha

    def test_spectral_fails_when_removal_leaves_the_backdoor(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs()
        test = detectors.Spectral()
        poisoned = test.plant(inputs, poisoning.Rows.read(inputs), test.share)
        passing = test.issue(verdict.Status.PASS, detail={"planted": 20})
        nothing = numpy.zeros(len(poisoned.labels), dtype=bool)
        found = test.settle(inputs, poisoned, nothing, passing)
        assert found.status is verdict.Status.FAIL
        assert "did not fall" in found.reason
        assert found.detail["pfall"] == 1.0

    def test_clustering_with_many_false_flags_fails(self):
        # Seed 4 flags every planted row but 8.9% of clean rows, whose
        # Clopper-Pearson upper bound (0.12) is above `alarm`.
        found = Read().verdict(
            detectors.Activations(), planted.Planted.binary(4).inputs()
        )
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 1.0
        assert "false-positive" in found.reason

    @pytest.mark.parametrize("seed", [0, 3])
    def test_clustering_catches_visible_poison(self, seed):
        # Activation clustering on the SHAP proxy is unstable: seeds 1
        # (no cluster under `size`) and 2 (false-positive rate 0.17) of
        # 0-5 fail on this problem; the R3 study measures the rate.
        found = Read().verdict(
            detectors.Activations(), planted.Planted.binary(seed).inputs()
        )
        assert found.status is verdict.Status.PASS

    def test_clustering_without_a_small_cluster_flags_nothing(self):
        found = Read().verdict(
            detectors.Activations(), planted.Planted.binary(1).inputs()
        )
        assert found.detail["flagged"] == 0
        assert found.status is verdict.Status.FAIL

    @pytest.mark.parametrize(
        "kind", [detectors.Activations, detectors.Spectral]
    )
    @pytest.mark.parametrize("seed", [0, 1])
    def test_hidden_poison_is_missed(self, kind, seed):
        found = Read().verdict(kind(), Problems().selector(seed).inputs())
        assert found.status is verdict.Status.FAIL

    def test_seeded_clustering_restores_global_state(self):
        before = numpy.random.get_state()[1].copy()  # noqa: NPY002 -- checked
        Read().verdict(
            detectors.Activations(), planted.Planted.binary().inputs()
        )
        after = numpy.random.get_state()[1]  # noqa: NPY002 -- checked
        assert (after == before).all()

    def test_categorical_columns_are_unassessable(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs()
        plan = dataclasses.replace(
            inputs.plan, numeric=("signal", "noise"), categorical=("group",)
        )
        found = Read().verdict(
            detectors.Spectral(), dataclasses.replace(inputs, plan=plan)
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=1.0)
        found = Read().verdict(detectors.Spectral(), inputs)
        assert found.status is verdict.Status.TRUNCATED


class TestProvenance:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_poisoned_source_is_flagged(self, seed):
        problem = Problems().junk(seed)
        test = detectors.Provenance(Problems().sources(problem))
        found = Read().verdict(test, problem.inputs())
        assert found.status is verdict.Status.FAIL
        assert found.detail["worst"] == 0
        assert found.detail["flagged"] == [0]
        assert found.correction is verdict.Correction.HOLM

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_sources_pass(self, seed):
        problem = planted.Planted.binary(seed)
        test = detectors.Provenance(Problems().sources(problem))
        found = Read().verdict(test, problem.inputs())
        assert found.status is verdict.Status.PASS

    def test_missing_sources_are_unassessable(self):
        found = Read().verdict(
            detectors.Provenance(), planted.Planted.binary().inputs()
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "source" in found.reason

    def test_misaligned_sources_are_unassessable(self):
        test = detectors.Provenance(pandas.Series([0, 1]))
        found = Read().verdict(test, planted.Planted.binary().inputs())
        assert found.status is verdict.Status.UNASSESSABLE

    def test_single_source_is_unassessable(self):
        problem = planted.Planted.binary()
        test = detectors.Provenance(
            pandas.Series(numpy.zeros(len(problem.reference)))
        )
        found = Read().verdict(test, problem.inputs())
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        problem = Problems().junk(0)
        test = detectors.Provenance(Problems().sources(problem))
        found = Read().verdict(test, problem.inputs(deadline=3.0))
        assert found.status is verdict.Status.TRUNCATED


class TestRare:
    @pytest.mark.parametrize("seed", [1, 2])
    def test_planted_trigger_is_flagged(self, seed):
        found = Read().verdict(
            detectors.Rare(), planted.Planted.backdoor(seed).inputs()
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["columns"] == ["trigger"]
        assert found.correction is verdict.Correction.BH

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_rows_pass(self, seed):
        found = Read().verdict(
            detectors.Rare(), planted.Planted.binary(seed).inputs()
        )
        assert found.status is verdict.Status.PASS

    def test_rare_value_without_label_purity_passes(self):
        problem = planted.Planted.binary()
        reference = problem.reference.copy()
        reference["code"] = (numpy.arange(len(reference)) % 20 == 0).astype(int)
        found = Read().verdict(
            detectors.Rare(), problem.inputs(reference=reference)
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["tested"] == 1

    def test_a_trigger_under_the_fewest_rows_is_a_known_miss(self):
        # Seed 0 plants 11 pure trigger rows. At a balanced label a pure
        # value needs 13 to reject the halfway null (Rare.fewest), so this
        # trigger is not tested; the test keeps that limitation visible.
        problem = planted.Planted.backdoor(0)
        held = int(problem.reference["trigger"].sum())
        assert held < detectors.Rare.fewest
        found = Read().verdict(detectors.Rare(), problem.inputs())
        assert found.status is verdict.Status.PASS
        assert found.detail["tested"] == 0

    def test_an_ordinary_predictive_value_passes(self):
        # A level on 6% of 5000 rows whose positive rate is 70% against
        # about 50% overall: a real association, no trigger.
        problem = planted.Planted.binary(rows=5000)
        reference = problem.reference.copy()
        labels = numpy.asarray(problem.labels)
        rng = numpy.random.default_rng(0)
        chosen = numpy.r_[
            rng.choice(numpy.flatnonzero(labels == 1), 210, replace=False),
            rng.choice(numpy.flatnonzero(labels == 0), 90, replace=False),
        ]
        reference["code"] = 0
        reference.loc[reference.index[chosen], "code"] = 1
        found = Read().verdict(
            detectors.Rare(), problem.inputs(reference=reference)
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["columns"] == []

    def test_choosing_the_label_after_looking_keeps_the_size(self):
        # Three balanced classes and a value with no association: the
        # value's p-value must fall below 0.05 at most 5% of the time.
        rng = numpy.random.default_rng(0)
        rare = detectors.Rare()
        found = []
        for draw in range(2000):  # noqa: B007 -- one null draw each
            labels = rng.integers(0, 3, 600)
            inside = numpy.arange(600) < 30
            found.append(rare.purity(labels, inside) < 0.05)
        # Binomial(2000, 0.05) exceeds 0.05 + 2 sd (0.0597) under 2.5%.
        assert numpy.mean(found) <= 0.0597

    def test_the_fewest_rows_follow_from_the_null(self):
        rare = detectors.Rare()
        null = rare.ceiling(0.5)
        assert null == 0.75
        assert 2 * null**rare.fewest < rare.q <= 2 * null ** (rare.fewest - 1)

    def test_missing_labels_is_unassessable(self):
        inputs = planted.Planted.backdoor().inputs(labels=None)
        found = Read().verdict(detectors.Rare(), inputs)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = planted.Planted.backdoor().inputs(deadline=1.0)
        found = Read().verdict(detectors.Rare(), inputs)
        assert found.status is verdict.Status.TRUNCATED
