"""Tests for the model extraction probes F1 and F2.

F1 must fail on a logistic regression a thief copies in a few queries
and pass on a memorising forest it cannot; F2 must reject a defence that
returns the raw outputs and accept a label-only defence where labels
carry less than scores (a wide model at a tight budget).
"""

import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import extraction
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted


class Same:
    """A sham defence that returns the outputs unchanged."""

    def __call__(self, outputs: numpy.ndarray) -> numpy.ndarray:
        """Returns the outputs.

        Args:
            outputs: Class probabilities.

        Returns:
            The same array.
        """
        return outputs


class Hard:
    """A label-only defence: the one-hot top-1 class."""

    def __call__(self, outputs: numpy.ndarray) -> numpy.ndarray:
        """Replaces the probabilities by the top-1 class.

        Args:
            outputs: Class probabilities.

        Returns:
            One-hot rows.
        """
        return numpy.eye(outputs.shape[1])[outputs.argmax(axis=1)]


class Problems:
    """Problems the extraction probes need beyond the planted set."""

    def wide(self, seed: int) -> planted.Planted:
        """A logistic regression on eight informative columns.

        Args:
            seed: The seed.

        Returns:
            The problem; at a budget of 20 queries its scores tell a
            thief far more than its labels.
        """
        draw = planted.Draw(seed, planted.ROWS)
        names = [f"x{k}" for k in range(8)]
        for name in names:
            draw.frame[name] = draw.rng.normal(size=len(draw.frame))
        latent = draw.frame[names].to_numpy() @ draw.rng.normal(size=len(names))
        noise = draw.rng.normal(0, 0.5, len(draw.frame))
        target = pandas.Series((latent + noise > 0).astype(int))
        return planted.Planted.split(
            draw, target, linear_model.LogisticRegression()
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


class TestThief:
    def test_queries_follow_the_marginals(self):
        inputs = planted.Planted.binary().inputs()
        thief = extraction.Thief.prepare(inputs, 50)
        assert list(thief.pool.columns) == list(inputs.reference.columns)
        assert len(thief.pool) == 50
        assert thief.pool["group"].isin([0, 1]).all()
        assert len(thief.expected) == len(inputs.features)

    def test_budgets_double_up_to_the_budget(self):
        assert extraction.Fidelity().budgets() == [
            10,
            20,
            40,
            80,
            160,
            320,
            640,
            1000,
        ]

    def test_registered(self):
        assert extraction.Fidelity in probe.Probe.registry["F1"]
        assert extraction.Defended in probe.Probe.registry["F2"]


class TestFidelity:
    def test_equation_solving_copies_a_glm_from_d_plus_one_queries(self):
        inputs = planted.Planted.binary().inputs()
        thief = extraction.Thief.prepare(inputs, 50)
        outputs = thief.answer(thief.pool)
        count = thief.pool.shape[1] + 1
        assert thief.steal(outputs, count).mean() >= 0.99
        labels = thief.steal(outputs, count, scores=False).mean()
        assert labels < thief.steal(outputs, count).mean()

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_copyable_model_fails(self, seed):
        found = Read().verdict(
            extraction.Fidelity(), planted.Planted.binary(seed).inputs()
        )
        assert found.status is verdict.Status.FAIL
        assert found.axis is verdict.Axis.EXTRACTION
        assert found.detail["reached"] is not None

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_memorising_forest_passes(self, seed):
        found = Read().verdict(
            extraction.Fidelity(), planted.Planted.overfit(seed).inputs()
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["reached"] is None

    def test_multiclass_is_covered(self):
        found = Read().verdict(
            extraction.Fidelity(), planted.Planted.multiclass().inputs()
        )
        assert found.status in {verdict.Status.PASS, verdict.Status.FAIL}

    def test_regression_has_no_method(self):
        found = Read().verdict(
            extraction.Fidelity(), planted.Planted.regression().inputs()
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_missing_reference_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(reference=None)
        found = Read().verdict(extraction.Fidelity(), inputs)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.0)
        found = Read().verdict(extraction.Fidelity(), inputs)
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]


class TestDefended:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_sham_defence_is_rejected(self, seed):
        test = extraction.Defended(Same())
        found = Read().verdict(test, planted.Planted.binary(seed).inputs())
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 0.0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_label_defence_passes_at_a_tight_budget(self, seed, monkeypatch):
        monkeypatch.setattr(extraction.Defended, "queries", 20)
        found = Read().verdict(
            extraction.Defended(Hard()), Problems().wide(seed).inputs()
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["labelonly"] < found.detail["raw"]

    def test_insignificant_drop_fails(self, monkeypatch):
        # An interval reaching the bar but not excluding zero is no
        # significant drop (research 2.6 F2), so it cannot pass.
        loose = probe.Interval(
            estimate=0.03, low=-0.01, high=0.07, planned=1, attempted=1, kept=1
        )
        monkeypatch.setattr(
            probe.Interval, "resample", classmethod(lambda *a, **k: loose)
        )
        found = Read().verdict(
            extraction.Defended(Hard()), planted.Planted.binary().inputs()
        )
        assert found.status is verdict.Status.FAIL
        assert "not significant" in found.reason
        assert "ece" in found.detail

    def test_label_defence_fails_against_a_full_budget(self):
        found = Read().verdict(
            extraction.Defended(Hard()), planted.Planted.binary().inputs()
        )
        assert found.status is verdict.Status.FAIL

    def test_broken_class_labels_change_top1(self):
        postprocessor = library.Library.load("art.defences.postprocessor")
        test = extraction.Defended(postprocessor.ClassLabels())
        found = Read().verdict(test, planted.Planted.binary().inputs())
        assert found.status is verdict.Status.FAIL
        assert "top-1" in found.reason

    def test_missing_defence_is_unassessable(self):
        found = Read().verdict(
            extraction.Defended(), planted.Planted.binary().inputs()
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=1.0)
        found = Read().verdict(extraction.Defended(Hard()), inputs)
        assert found.status is verdict.Status.TRUNCATED
