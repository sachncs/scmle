"""Tests for the holistic verdict record and its closed sets."""

import json

import pytest

from scmle.contracts import errors
from scmle.evaluation.holistic import verdict


class TestStatus:
    def test_reporting_order_puts_failures_first_and_passes_last(self):
        ranked = sorted(verdict.Status, key=lambda status: status.rank)
        assert ranked[0] is verdict.Status.FAIL
        assert ranked[-1] is verdict.Status.PASS
        assert len(ranked) == len(set(ranked)) == 6

    def test_only_measured_statuses_are_available(self):
        available = {s for s in verdict.Status if s.available}
        assert available == {
            verdict.Status.PASS,
            verdict.Status.FAIL,
            verdict.Status.TRUNCATED,
        }

    def test_every_value_is_one_word(self):
        for kind in (
            verdict.Status,
            verdict.Axis,
            verdict.Cost,
            verdict.Correction,
        ):
            assert all(member.value.isalpha() for member in kind)


class TestThreshold:
    def test_ceiling_fails_only_when_the_lower_bound_is_above(self):
        bar = verdict.Ceiling(name="parity", value=0.1)
        assert bar.breached(0.11, 0.3)
        assert not bar.breached(0.05, 0.3)
        assert not bar.breached(0.1, 0.1)

    def test_floor_fails_only_when_the_upper_bound_is_below(self):
        bar = verdict.Floor(name="impact", value=0.8)
        assert bar.breached(0.5, 0.79)
        assert not bar.breached(0.5, 0.85)

    def test_round_trip_keeps_the_subclass(self):
        for bar in (
            verdict.Ceiling(name="leak", value=0.6),
            verdict.Floor(name="cover", value=0.93),
        ):
            back = verdict.Threshold.decode(bar.encode())
            assert back == bar and type(back) is type(bar)

    def test_unknown_kind_is_refused(self):
        with pytest.raises(errors.InputError, match="threshold kind"):
            verdict.Threshold.decode({"kind": "band", "name": "x", "value": 1})


class TestVerdict:
    def build(self, **changes):
        fields = {
            "status": verdict.Status.FAIL,
            "ids": ("C1", "C2"),
            "axis": verdict.Axis.FAIRNESS,
            "cost": verdict.Cost.CHEAP,
            "statistic": 0.31,
            "low": 0.2,
            "high": 0.42,
            "threshold": verdict.Ceiling(name="parity", value=0.1),
            "family": "fairness",
            "correction": verdict.Correction.HOLM,
            "citations": ("[40]", "[41]"),
            "reason": "",
            "detail": {"rates": {"privileged": 0.7, "unprivileged": 0.39}},
        }
        fields.update(changes)
        return verdict.Verdict(**fields)

    def test_encode_is_json_and_decodes_to_an_equal_verdict(self):
        found = self.build()
        text = json.dumps(found.encode())
        assert verdict.Verdict.decode(json.loads(text)) == found

    def test_encode_carries_the_available_key_gates_read(self):
        assert self.build().encode()["available"] is True
        skipped = self.build(status=verdict.Status.SKIPPED, statistic=None)
        assert skipped.encode()["available"] is False

    def test_minimal_verdict_round_trips(self):
        found = verdict.Verdict(
            status=verdict.Status.UNASSESSABLE,
            ids=("G1",),
            axis=verdict.Axis.PRIVACY,
            cost=verdict.Cost.MID,
            reason="no development labels",
        )
        back = verdict.Verdict.decode(found.encode())
        assert back == found and back.threshold is None

    def test_records_are_frozen(self):
        with pytest.raises(AttributeError):
            self.build().status = verdict.Status.PASS  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("status", "not_assessable"),
            ("axis", "security"),
            ("cost", "expensive"),
            ("correction", "bonferroni"),
        ],
    )
    def test_values_outside_the_closed_sets_are_refused(self, key, value):
        layout = self.build().encode()
        layout[key] = value
        with pytest.raises(errors.InputError, match="unknown"):
            verdict.Verdict.decode(layout)

    def test_missing_required_keys_are_refused(self):
        layout = self.build().encode()
        del layout["axis"]
        with pytest.raises(errors.InputError, match="axis"):
            verdict.Verdict.decode(layout)
