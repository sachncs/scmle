"""Tests for the admission audits: label disparity (C14), proxies (C30)."""

import dataclasses
import itertools

from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import admission
from scmle.evaluation.holistic import verdict
from tests import planted


class Proxied:
    """Planted problems with a feature that stands in for `group`."""

    def build(self, seed, rows, spread):
        """Adds `zip`, the group plus noise of the given spread.

        Args:
            seed: The seed.
            rows: Development rows.
            spread: Standard deviation of the noise (small is a strong
                proxy).

        Returns:
            The planted problem.
        """
        draw = planted.Draw(seed, rows)
        noise = draw.rng.normal(0, spread, len(draw.frame))
        draw.frame["zip"] = draw.frame["group"] + noise
        return planted.Planted.split(
            draw,
            draw.label(0.5),
            linear_model.LogisticRegression(),
            defect="proxy",
            columns=("zip",),
        )


class TestPrevalence:
    def test_planted_label_gap_fails(self):
        report = admission.Prevalence().compute(
            planted.Planted.biased(seed=0, rows=1000).inputs()
        )
        assert report["status"] == "fail"
        assert {"imbalance", "divergence", "disparity"} <= set(report["detail"])

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=2000)
            report = admission.Prevalence().compute(problem.inputs())
            assert report["status"] == "pass", (seed, report["reason"])

    def test_without_development_labels_reads_evaluation_rows(self):
        problem = planted.Planted.biased(seed=0, rows=1000)
        report = admission.Prevalence().compute(problem.inputs(labels=None))
        assert report["status"] == "fail"

    def test_a_column_of_three_levels_is_audited(self):
        inputs = planted.Planted.biased(seed=0, rows=1000).inputs()
        changed = {}
        for name in ("features", "reference"):
            frame = getattr(inputs, name).copy()
            frame.loc[frame.index[::3], "group"] = 2
            changed[name] = frame
        report = admission.Prevalence().compute(
            dataclasses.replace(inputs, **changed)
        )
        assert not report["reason"].startswith("error"), report["reason"]
        assert "divergence" in report["detail"]

    def test_small_groups_never_pass(self):
        problem = planted.Planted.binary(rows=100)
        report = admission.Prevalence().compute(problem.inputs())
        assert report["status"] != "pass"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        assert admission.Prevalence().compute(inputs)["status"] == "truncated"


class TestProxy:
    def test_planted_proxy_fails_and_is_named(self):
        for seed in range(3):
            problem = Proxied().build(seed, 400, 0.3)
            found = verdict.Verdict.decode(
                admission.Proxy().compute(problem.inputs())
            )
            assert found.status is verdict.Status.FAIL, seed
            assert found.detail["features"]["group"].startswith("zip")

    def test_clean_twin_passes(self):
        for seed in range(3):
            report = admission.Proxy().compute(
                planted.Planted.binary(seed=seed, rows=1000).inputs()
            )
            assert report["status"] == "pass", (seed, report["reason"])

    def test_without_development_rows_is_unassessable(self):
        report = admission.Proxy().compute(
            planted.Planted.binary().inputs(reference=None)
        )
        assert report["status"] == "unassessable"
        assert "development rows" in report["reason"]

    def test_runs_on_every_task(self):
        problem = planted.Planted.regression(rows=1000)
        report = admission.Proxy().compute(problem.inputs())
        assert report["status"] == "pass"

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.binary().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert admission.Proxy().compute(inputs)["status"] == "skipped"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = Proxied().build(0, 400, 0.3).inputs(deadline=100.0)
        assert admission.Proxy().compute(inputs)["status"] == "truncated"
