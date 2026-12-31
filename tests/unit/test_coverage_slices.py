"""Coverage and set size per declared slice, descriptive unless the flag is certified."""

import json

import numpy
import pandas
import pytest

from scmle.assurance import coverage_run
from scmle.assurance import coverage_slices
from scmle.contracts import errors


class CoverageSlices:
    """Fixtures and helpers the coverage slices tests share."""

    @staticmethod
    def descriptive_gate():
        return coverage_slices.Gate(
            status=coverage_slices.DESCRIPTIVE, reason="test"
        )


class TestCoverageSlices:
    """The coverage slices tests."""

    def test_categorical_levels_are_the_labels_and_a_new_level_is_kept(self):
        reference = pandas.Series(["a", "b", "a", "b"])
        test = pandas.Series(["a", "c", "b"])
        labels = coverage_slices.Column(
            values=test, reference=reference
        ).bucket()
        assert list(labels) == ["a", "c", "b"]

    def test_numeric_bands_come_from_the_reference_rows_only(self):
        reference = pandas.Series(numpy.arange(100.0))
        test = pandas.Series([0.0, 30.0, 60.0, 99.0, 500.0, -5.0])
        labels = coverage_slices.Column(
            values=test, reference=reference
        ).bucket()
        assert list(labels) == [
            "band 1",
            "band 2",
            "band 3",
            "band 4",
            "band 4",
            "band 1",
        ]

    def test_too_many_levels_is_not_assessable(self):
        reference = pandas.Series([f"u{i}" for i in range(50)])
        assert (
            coverage_slices.Column(
                values=reference, reference=reference
            ).bucket()
            is None
        )

    def test_the_summary_gives_coverage_interval_size_and_a_descriptive_flag(
        self,
    ):
        # Enforces website/src/pages/docs/artifacts.astro:61.
        rng = numpy.random.default_rng(0)
        labels = numpy.array(["x"] * 200 + ["y"] * 200 + ["z"] * 5)
        inside = rng.random(405) < 0.9
        sizes = numpy.where(labels == "x", 1.0, 2.0)

        found = CoverageSlices.descriptive_gate().summary(
            inside, sizes, labels, 0.9
        )

        assert found["descriptive"] is True
        assert found["skipped_for_support"] == 1
        by_name = {s["slice"]: s for s in found["slices"]}
        assert set(by_name) == {"x", "y"}
        assert (
            by_name["x"]["mean_size"] == 1.0
            and by_name["y"]["mean_size"] == 2.0
        )
        assert (
            by_name["x"]["lower"]
            <= by_name["x"]["coverage"]
            <= by_name["x"]["upper"]
        )
        assert found["flagged"] == []
        assert all(not s["flag_certified"] for s in found["slices"])
        assert found["flag_gate"]["status"] == "descriptive"

    def test_a_badly_undercovered_slice_is_flagged_and_certified_only_when_gating(
        self,
    ):
        # Enforces website/src/pages/docs/artifacts.astro:61.
        rng = numpy.random.default_rng(1)
        labels = numpy.array(["ok"] * 300 + ["bad"] * 300)
        inside = numpy.concatenate(
            [rng.random(300) < 0.9, rng.random(300) < 0.5]
        )
        sizes = numpy.ones(600)

        loose = CoverageSlices.descriptive_gate().summary(
            inside, sizes, labels, 0.9
        )
        gated = coverage_slices.Gate(
            status=coverage_slices.GATING, reason="test", rows=200
        ).summary(inside, sizes, labels, 0.9)

        assert loose["flagged"] == ["bad"] == gated["flagged"]
        assert loose["descriptive"] is True and gated["descriptive"] is False
        assert not any(s["flag_certified"] for s in loose["slices"])
        assert all(s["flag_certified"] for s in gated["slices"])

    def test_a_slice_below_the_certified_size_is_not_certified(self):
        # Enforces website/src/pages/docs/qualification.astro:123.
        labels = numpy.array(["a"] * 60 + ["b"] * 300)
        inside = numpy.ones(360, dtype=bool)
        gate = coverage_slices.Gate(
            status=coverage_slices.GATING, reason="test", rows=100
        )
        found = gate.summary(inside, numpy.ones(360), labels, 0.9)
        by_name = {s["slice"]: s for s in found["slices"]}
        assert by_name["a"]["flag_certified"] is False
        assert by_name["b"]["flag_certified"] is True

    def test_the_flag_gate_follows_the_stored_certificate(self, tmp_path):
        # Enforces website/src/pages/docs/artifacts.astro:61.
        path = tmp_path / "c.json"
        assert coverage_slices.Gate.read(path).status == "descriptive"
        entry = {
            "method_hash": coverage_slices.Gate.fingerprint(),
            "passed": True,
            "min_certified_rows": 100,
        }
        path.write_text(json.dumps({"gates": {"G5b": entry}}))
        gate = coverage_slices.Gate.read(path)
        assert gate.status == "gating" and gate.rows == 100
        entry["passed"] = False
        path.write_text(json.dumps({"gates": {"G5b": entry}}))
        assert coverage_slices.Gate.read(path).status == "descriptive"
        entry.update(passed=True, method_hash="0" * 64)
        path.write_text(json.dumps({"gates": {"G5b": entry}}))
        assert "stale" in coverage_slices.Gate.read(path).reason

    def test_infinite_sizes_give_no_mean(self):
        inside = numpy.ones(40, dtype=bool)
        sizes = numpy.full(40, numpy.inf)
        found = coverage_slices.Gate.read().summary(
            inside, sizes, numpy.array(["a"] * 40), 0.9
        )
        assert found["slices"][0]["mean_size"] is None


class TestCalibration:
    """The slice flag's null follows the calibration size it is given."""

    def test_a_shared_quantile_gives_a_larger_p_value(self):
        """The beta-binomial is wider than the binomial at the same floor."""
        labels = numpy.array(["x"] * 200 + ["y"] * 200)
        inside = numpy.ones(400, dtype=bool)
        inside[:24] = False
        sizes = numpy.ones(400)
        free = CoverageSlices.descriptive_gate().summary(
            inside, sizes, labels, 0.95
        )
        shared = CoverageSlices.descriptive_gate().summary(
            inside, sizes, labels, 0.95, calibration=200
        )
        assert (
            shared["slices"][0]["flag_p_value"]
            > (free["slices"][0]["flag_p_value"])
        )


class TestDeclared:
    """`coverage_run` passes each method's calibration size to the flag."""

    def test_residual_and_pooled_use_the_stored_score_count(self):
        """Shared-quantile methods get it; `cv_plus` and class sets do not."""
        seen = []

        class Calibrator:
            """The stored scores of a pooled calibration."""

            kind = "regression"
            scores = (0.0,) * 40

        class Bundle:
            """A bundle that serves fixed intervals and sets."""

            conformal = Calibrator()
            quantile = None

            def interval(self, features, coverage, method):
                """A band of width two around zero."""
                if method == "quantile":
                    raise errors.ArtifactError("none")
                return pandas.DataFrame(
                    {"lower": numpy.full(len(features), -1.0), "upper": 1.0}
                )

            def sets(self, features, level, conditional):
                """The same one-label set for every row."""
                return [{"a"}] * len(features)

        original = coverage_slices.Gate.summary

        def record(gate, inside, sizes, labels, nominal, calibration=None):
            """Notes the calibration size and summarises as before."""
            seen.append(calibration)
            return original(gate, inside, sizes, labels, nominal)

        features = pandas.DataFrame({"a": numpy.zeros(40)})
        slices = {"g": numpy.array(["p", "q"] * 20)}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(coverage_slices.Gate, "summary", record)
            coverage_run.Intervals().measure(
                Bundle(), features, numpy.zeros(40), (0.9,), slices
            )
            coverage_run.Sets().measure(
                Bundle(), features, ["a"] * 40, (0.9,), slices
            )
        assert seen == [40, None, 40, None]
