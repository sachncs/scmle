"""The HTML run report built from a completed run."""

import types

import pandas

from scmle.artifacts import report
from scmle.evaluation.holistic import verdict


class UnitRunreport:
    """Fixtures and helpers the unit runreport tests share."""

    @staticmethod
    def run(
        evaluation=None,
        diagnostics=None,
        warning=None,
        importance=None,
        assessment=None,
    ):
        profile = types.SimpleNamespace(
            quality=("missing <a>", "warn"),
            risks=("risky",),
            admonition=warning,
        )
        plan = types.SimpleNamespace(summary=lambda: "line one\nline <two>")
        return types.SimpleNamespace(
            identifier="run_<1>",
            evaluation={"metrics": {"accuracy": 0.91234, "f1": 0.5}}
            | (evaluation or {}),
            diagnostics=diagnostics or {},
            assessment=assessment,
            profile=profile,
            plan=plan,
            salience=lambda: (
                importance
                if importance is not None
                else pandas.DataFrame({"feature": [], "importance": []})
            ),
            summary=lambda: "done & dusted",
            model="ridge",
        )


LEADERBOARD = pandas.DataFrame({"model": ["ridge"], "score": [0.9]})


class TestUnitRunreport:
    """The unit runreport tests."""

    def test_the_page_escapes_and_lists_the_run_facts(self):
        page = report.Renderer().render(UnitRunreport.run(), LEADERBOARD)
        assert page.startswith("<!doctype html><meta charset=utf-8>")
        assert "<title>run_&lt;1&gt;</title><h1>run_&lt;1&gt;</h1>" in page
        assert "<p><b>done &amp; dusted</b></p>" in page
        assert (
            "<h2>Findings</h2><ul><li>missing &lt;a&gt;</li><li>warn</li>"
            "<li>risky</li></ul>"
        ) in page
        assert "<tr><td>accuracy</td><td>0.9123</td></tr>" in page
        assert "<tr><td>f1</td><td>0.5000</td></tr>" in page
        assert "<h2>Final test metrics (ridge)</h2>" in page
        assert (
            "<h2>Feature importance (permutation)</h2><p>unavailable</p>"
            in page
        )
        assert "<ul><li>unavailable</li></ul>" in page
        assert "<p>line one<br>line &lt;two&gt;</p></details>" in page
        assert "<p>no checks were available</p>" in page
        assert "Brier" not in page
        assert (
            "<h2>Coverage matrix</h2><p>no holistic assessment was conducted</p>"
        ) in page

    def test_the_coverage_matrix_comes_before_the_findings(self):
        layout = {
            "table": {"task": "binary", "counts": {}, "cells": []},
            "verdicts": {},
            "review": {"alpha": 0.05, "tests": 0, "expected": 0.0},
        }
        page = report.Renderer().render(
            UnitRunreport.run(assessment=layout), LEADERBOARD
        )
        assert page.index("<h2>Coverage matrix</h2>") < page.index(
            "<h2>Findings</h2>"
        )
        assert "<p>Task binary: no cells</p>" in page

    def test_the_screening_warning_comes_first_and_bold(self):
        page = report.Renderer().render(
            UnitRunreport.run(warning="warn"), LEADERBOARD
        )
        assert (
            "<ul><li><b>WARNING warn</b></li><li>missing &lt;a&gt;</li>"
            "<li>risky</li></ul>"
        ) in page

    def test_a_lone_warning_replaces_the_none_item(self):
        result = UnitRunreport.run(warning="only")
        result.profile.quality = ("only",)
        result.profile.risks = ()
        page = report.Renderer().render(result, LEADERBOARD)
        assert "<ul><li><b>WARNING only</b></li></ul>" in page
        result.profile.admonition = None
        result.profile.quality = ()
        page = report.Renderer().render(result, LEADERBOARD)
        assert "<h2>Findings</h2><ul><li>none</li></ul>" in page

    def test_importance_calibration_and_explanations_are_shown(self):
        importance = pandas.DataFrame(
            {
                "feature": [f"f{i}" for i in range(12)],
                "importance": [0.123456] * 12,
            }
        )
        result = UnitRunreport.run(
            evaluation={"explanations": {"shap": {}, "lime": {}}},
            diagnostics={
                "calibration": {
                    "brier_score": 0.12345,
                    "expected_calibration_error": 0.05,
                }
            },
            importance=importance,
        )
        page = report.Renderer().render(result, LEADERBOARD)
        assert "<td>0.1235</td>" in page
        assert "f9" in page
        assert "f10" not in page
        assert (
            "<p>Brier score 0.1235, expected calibration error 0.0500</p>"
            in page
        )
        assert (
            '<li><a href="explanations/lime.html">lime</a></li>'
            '<li><a href="explanations/shap.html">shap</a></li>'
        ) in page

    def test_reliability_lists_every_check_with_results(self):
        result = UnitRunreport.run(
            evaluation={
                "health": {"verdict": "ok", "note": "fine"},
                "learning": {
                    "verdict": "flat",
                    "gains": {"last": 0.01, "total": -0.2},
                },
            },
            diagnostics={
                "slice_performance": {
                    "worst": [
                        {
                            "feature": "age",
                            "slice": "old",
                            "rows": 7,
                            "gap": -0.1,
                        }
                    ]
                },
            },
        )
        assert report.Renderer.reliability(result) == (
            "<p>Fit health: <b>ok</b> (fine)</p>"
            "<p>Learning curve: <b>flat</b> (last step +0.0100, whole curve "
            "-0.2000)</p>"
            "<p>Weakest slice: age = old (7 rows, -0.100 versus overall)</p>"
        )

    def test_reliability_skips_checks_without_results(self):
        result = UnitRunreport.run(
            diagnostics={"slice_performance": {"worst": []}}
        )
        assert report.Renderer.reliability(result) == (
            "<p>no checks were available</p>"
        )


class TestSkippedCurve:
    """A learning curve whose refits raised is reported as skipped."""

    def test_the_reason_is_named_not_read_as_a_curve(self):
        """The record has no verdict or gains, only a skip reason."""
        result = UnitRunreport.run(
            evaluation={"learning": {"skipped": "failed: <x>"}}
        )
        assert report.Renderer.reliability(result) == (
            "<p>Learning curve: skipped (failed: &lt;x&gt;)</p>"
        )


class TestAxisLines:
    """The report lines of D17, D3, D1, K8, M1 and M3, read as stored."""

    @staticmethod
    def page(verdicts):
        layout = {
            "verdicts": {
                name: found.encode() for name, found in verdicts.items()
            },
            "table": {"task": "binary_classification", "cells": []},
            "review": {"tests": 0, "alpha": 0.05, "expected": 0.0},
        }
        return report.Renderer().render(
            UnitRunreport.run(assessment=layout), LEADERBOARD
        )

    @staticmethod
    def made(axis, codes, status=None, **fields):
        return verdict.Verdict(
            status=status or verdict.Status.PASS,
            ids=codes,
            axis=axis,
            cost=verdict.Cost.CHEAP,
            **fields,
        )

    def test_evasion_states_noise_excess_and_each_attack(self):
        evasion = verdict.Axis.EVASION
        page = self.page(
            {
                "evasion_noise": self.made(
                    evasion,
                    ("D17",),
                    statistic=0.02,
                    low=0.01,
                    high=0.03,
                    threshold=verdict.Ceiling(name="fragile", value=0.1),
                ),
                "evasion_excess": self.made(
                    evasion,
                    ("D3", "D8", "D17"),
                    verdict.Status.FAIL,
                    statistic=0.3,
                    low=0.2,
                    high=0.4,
                    threshold=verdict.Ceiling(name="excess", value=0.1),
                    detail={"attack": 0.35, "random": 0.05},
                ),
                "evasion_tree": self.made(
                    evasion,
                    ("D1",),
                    verdict.Status.UNASSESSABLE,
                    reason="the tree attack needs one <tree>",
                ),
            }
        )
        block = page.split("<h3>Evasion</h3>")[1].split("<table>")[0]
        assert block.startswith("<p>3 verdict(s): 1 fail, 1 unassessable")
        assert (
            "<p>Random-noise flip rate (D17): 0.0200 [0.0100, 0.0300] "
            "against ceiling fragile 0.1000, pass</p>"
        ) in block
        assert (
            "<p>Attack success beyond random noise (D3, D17): 0.3000 "
            "[0.2000, 0.4000] against ceiling excess 0.1000, fail; attack "
            "0.3500, random 0.0500</p>"
        ) in block
        assert (
            "<p>Decision-tree attack success (D1): n/a, unassessable "
            "(the tree attack needs one &lt;tree&gt;)</p>"
        ) in block

    def test_data_states_the_split_optimism(self):
        page = self.page(
            {
                "splits": self.made(
                    verdict.Axis.DATA,
                    ("K8",),
                    verdict.Status.FAIL,
                    statistic=0.08,
                    low=0.03,
                    high=0.13,
                    threshold=verdict.Ceiling(name="optimism", value=0.0),
                    detail={"random": 0.9, "honest": 0.82, "design": "groups"},
                )
            }
        )
        assert (
            "<p>Random-split optimism over the groups split (K8): 0.0800 "
            "[0.0300, 0.1300] against ceiling optimism 0.0000, fail; "
            "random 0.9000, honest 0.8200</p>"
        ) in page

    def test_reproducibility_states_determinism_latency_and_size(self):
        reproducibility = verdict.Axis.REPRODUCIBILITY
        page = self.page(
            {
                "determinism": self.made(
                    reproducibility,
                    ("M1",),
                    statistic=0.0,
                    low=0.0,
                    high=0.0,
                    threshold=verdict.Ceiling(name="mismatch", value=0.0),
                    detail={"rows": 50, "differing": 0},
                ),
                "latency": self.made(
                    reproducibility,
                    ("M3",),
                    verdict.Status.UNASSESSABLE,
                    statistic=1.2,
                    low=1.0,
                    high=1.5,
                    reason="no latency limit declared: measured, not tested",
                    detail={
                        "p50": 0.5,
                        "p50low": 0.4,
                        "p50high": 0.6,
                        "p95": 1.0,
                        "p95low": 0.9,
                        "p95high": 1.2,
                        "p99": 2.0,
                        "p99low": 1.5,
                        "p99high": None,
                        "throughput": 1000.0,
                        "memory": 2.5,
                        "energy": 0.1,
                        "basis": "estimate",
                    },
                ),
                "footprint": self.made(
                    reproducibility,
                    ("M3",),
                    statistic=0.25,
                    low=0.25,
                    high=0.25,
                    threshold=verdict.Ceiling(name="size", value=10.0),
                ),
            }
        )
        assert (
            "<p>Share of rows whose same-seed refits differ (M1): 0.0000 "
            "[0.0000, 0.0000] against ceiling mismatch 0.0000, pass; 0 of "
            "50 rows</p>"
        ) in page
        assert (
            "<p>Single-row latency, 95th percentile with headroom, ms (M3): "
            "1.2000 [1.0000, 1.5000], unassessable (no latency limit "
            "declared: measured, not tested); p50 0.5000 [0.4000, 0.6000], "
            "p95 1.0000 [0.9000, 1.2000], p99 2.0000 ms; throughput "
            "1000.0000 rows/s, peak memory 2.5000 MB, energy 0.1000 mJ per "
            "row (estimate)</p>"
        ) in page
        assert (
            "<p>Model size in MB (M3): 0.2500 [0.2500, 0.2500] against "
            "ceiling size 10.0000, pass</p>"
        ) in page
