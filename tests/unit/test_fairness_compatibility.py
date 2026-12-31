"""Tests for the AIF360 compatibility probe (C0) and its pinned gaps."""

import importlib.util

from aif360.algorithms import preprocessing
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import compatibility
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import verdict
from tests import planted


class Broken:
    """An AIF360 metric method that raises, as a broken upstream would."""

    def __init__(self, error):
        self.error = error

    def __call__(self, *arguments, **keywords):
        raise self.error


class TestCompatibility:
    def test_every_metric_runs_on_a_clean_input(self):
        found = verdict.Verdict.decode(
            compatibility.Compatibility().compute(
                planted.Planted.binary().inputs()
            )
        )
        assert found.status is verdict.Status.PASS
        assert found.statistic == 1.0 and found.detail["failed"] == ""
        assert set(found.detail["pinned"]) >= {"LFR", "PrejudiceRemover"}

    def test_a_broken_metric_fails(self, monkeypatch):
        monkeypatch.setattr(
            library.Library.load("aif360.metrics").ClassificationMetric,
            "theil_index",
            Broken(ValueError("upstream change")),
        )
        found = verdict.Verdict.decode(
            compatibility.Compatibility().compute(
                planted.Planted.binary().inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["failed"] == "theil_index"

    def test_recheck_lists_pins_whose_module_now_imports(self, monkeypatch):
        real = importlib.util.find_spec
        monkeypatch.setattr(
            compatibility.importlib.util,
            "find_spec",
            lambda name: object() if name == "cvxpy" else real(name),
        )
        assert "OptimPreproc" in compatibility.Compatibility().recheck()

    def test_undeclared_sensitive_is_unassessable(self):
        report = compatibility.Compatibility().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.binary().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        report = compatibility.Compatibility().compute(inputs)
        assert report["status"] == "skipped"


class TestPins:
    @pytest.mark.xfail(
        raises=TypeError,
        strict=True,
        reason="LFR passes disp to SciPy's fmin_l_bfgs_b, which dropped it",
    )
    def test_lfr_fits(self):
        bridge = dataset.Panel.build(
            planted.Planted.binary(rows=60).inputs()
        ).bridges[0]
        privileged, unprivileged = bridge.attributes[0].conditions()
        preprocessing.LFR(
            unprivileged_groups=unprivileged,
            privileged_groups=privileged,
            k=2,
            verbose=0,
        ).fit(bridge.truth, maxiter=5, maxfun=5)
