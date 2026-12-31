"""Subgroup coverage and the forward-in-time check."""

import numpy
import pandas
import pytest
from scipy import stats

from scmle.assurance.custody import sealed
from scmle.assurance.robustness import coverage
from scmle.assurance.robustness import forward
from scmle.assurance.robustness import shift
from scmle.contracts import errors


class TestRobustnessCoverageForward:
    """The robustness coverage forward tests."""

    def test_without_a_reference_every_level_is_unverifiable_never_pass(self):
        sample = pandas.Series(["a"] * 30 + ["b"] * 70, name="g")
        rows = coverage.Cell.represent(sample, None)
        assert {r.status for r in rows} == {shift.Status.UNVERIFIABLE}
        assert [r.level for r in rows] == ["a", "b"]

    def test_the_interval_is_the_exact_one_and_decides_pass_or_fail(self):
        sample = pandas.Series(["a"] * 30 + ["b"] * 70, name="g")
        rows = {
            r.level: r
            for r in coverage.Cell.represent(sample, {"a": 0.3, "b": 0.7})
        }
        exact = stats.binomtest(30, 100).proportion_ci(0.95, method="exact")
        assert rows["a"].interval == pytest.approx((exact.low, exact.high))
        assert rows["a"].status is shift.Status.PASS and rows["a"].share == 0.3
        gap = {
            r.level: r
            for r in coverage.Cell.represent(sample, {"a": 0.6, "b": 0.4})
        }
        assert (
            gap["a"].status is shift.Status.FAIL
            and gap["b"].status is shift.Status.FAIL
        )

    def test_a_level_missing_from_the_sample_or_the_deployment_is_listed(self):
        sample = pandas.Series(["a"] * 50, name="g")
        rows = {
            r.level: r
            for r in coverage.Cell.represent(sample, {"a": 0.5, "z": 0.5})
        }
        assert rows["z"].count == 0 and rows["z"].status is shift.Status.FAIL
        only_sample = {
            r.level: r for r in coverage.Cell.represent(sample, {"a": 1.0})
        }
        assert only_sample["a"].status is shift.Status.PASS

    def test_missing_values_are_their_own_level_and_input_is_validated(self):
        sample = pandas.Series(["a", None, "a", None], name="g")
        assert {r.level for r in coverage.Cell.represent(sample, None)} == {
            "a",
            coverage.MISSING_LEVEL,
        }
        assert coverage.Cell.shares(sample)["a"] == 0.5
        with pytest.raises(ValueError, match="empty"):
            coverage.Cell.represent(pandas.Series([], dtype=object), None)
        with pytest.raises(ValueError, match="alpha"):
            coverage.Cell.represent(sample, None, alpha=1.0)
        record = coverage.Cell.represent(sample, {"a": 0.5})[0].encode()
        assert record["status"] in {"pass", "fail"}

    @staticmethod
    def forward_set(rows=300, beta=0.8, seed=0):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        frame = pandas.DataFrame({"f": x, "g": rng.normal(size=rows)})
        target = pandas.Series(beta * x + rng.normal(size=rows), name="y")
        vault = sealed.Vault(sealed.Journal(), process=False)
        held = vault.seal("final_test", frame, target, tuple(range(rows)))
        return vault, held

    @staticmethod
    def encode(series):
        return series.to_numpy(dtype=float)

    @staticmethod
    def opens(vault):
        return [e for e in vault.log.entries if e["event"] == "open"]

    def test_f_is_opened_once_and_logged_under_the_forward_actor(self):
        vault, held = self.forward_set()
        result = forward.Forward.check(
            held,
            {"f": 0.5, "g": 0.0},
            self.encode,
            temporal=True,
            seed=0,
            bootstrap=100,
        )
        assert result.status == "checked" and result.opened
        assert len(self.opens(vault)) == 1
        assert self.opens(vault)[0]["actor"] == forward.ACTOR
        by_name = {f.name: f for f in result.findings}
        assert by_name["f"].label == forward.HOLDS
        assert by_name["g"].label == forward.INCONCLUSIVE
        check = by_name["f"].check
        assert check.subset.value == "F" and check.tier.value == "unverified"
        with pytest.raises(errors.LeakageError):
            held.open(held.mint())
        vault.log.verify()

    def test_a_reversed_effect_is_labelled_unstable_over_time(self):
        held = self.forward_set(beta=-0.8)[1]
        result = forward.Forward.check(
            held, {"f": 0.5}, self.encode, temporal=True, seed=0, bootstrap=100
        )
        (finding,) = result.findings
        assert finding.label == forward.UNSTABLE
        assert finding.check.decision.value == "warn"

    def test_a_negative_effect_on_x_that_holds_forward_holds(self):
        held = self.forward_set(beta=-0.8)[1]
        (finding,) = forward.Forward.check(
            held, {"f": -0.5}, self.encode, temporal=True, seed=0, bootstrap=100
        ).findings
        assert finding.label == forward.HOLDS

    def test_non_temporal_data_a_missing_set_and_no_findings_skip_without_opening(
        self,
    ):
        vault, held = self.forward_set()
        for kwargs, text in (
            ({"temporal": False}, "not temporal"),
            ({"temporal": True, "source": None}, "no forward set"),
        ):
            source = kwargs.pop("source", held)
            result = forward.Forward.check(
                source, {"f": 0.5}, self.encode, seed=0, **kwargs
            )
            assert result.status == "skipped" and not result.opened
            assert text in result.reason
        empty = forward.Forward.check(
            held, {}, self.encode, temporal=True, seed=0
        )
        assert empty.status == "skipped" and "not opened" in empty.reason
        assert self.opens(vault) == []

    def test_a_finding_whose_column_is_absent_is_inconclusive(self):
        held = self.forward_set()[1]
        result = forward.Forward.check(
            held,
            {"gone": 0.5},
            self.encode,
            temporal=True,
            seed=0,
            bootstrap=20,
        )
        assert result.findings[0].label == forward.INCONCLUSIVE
        assert result.findings[0].check is None
        assert result.encode()["findings"][0]["effects"]["forward"] is None

    def test_labels_follow_the_interval_and_the_sign_on_x(self):
        assert forward.Finding.verdict(0.3, 0.1, 0.4) == forward.HOLDS
        assert forward.Finding.verdict(0.3, -0.4, -0.1) == forward.UNSTABLE
        assert forward.Finding.verdict(-0.3, -0.4, -0.1) == forward.HOLDS
        assert forward.Finding.verdict(-0.3, 0.1, 0.4) == forward.UNSTABLE
        assert forward.Finding.verdict(0.3, -0.1, 0.4) == forward.INCONCLUSIVE
