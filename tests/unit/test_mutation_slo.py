"""The SLO contract's statuses, refusals and records, word for word."""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.monitoring import slo
import scmle.monitoring.observability
from tests.unit.test_slo import Slo

NOW = "2026-10-20T12:00:00+00:00"
EARLIER = "2026-10-19T12:00:00+00:00"


class TestMutationSlo:
    """The mutation slo tests."""

    @staticmethod
    def assessment(**changes) -> slo.Assessment:
        values = {
            "target": Slo.target(),
            "observed": NOW,
            "status": slo.Status.PASS,
            "samples": 2,
            "windowed": 2,
            "maximum": 100.0,
            "remaining": 0.5,
            "reason": "fine",
        }
        values.update(changes)
        return slo.Assessment(**values)

    def test_require_text_refuses_a_non_string_and_a_blank(self) -> None:
        for value in (5, "  "):
            with pytest.raises(
                errors.InputError, match=r"^x must not be empty$"
            ):
                slo.Slo.require(value, "x")
        assert slo.Slo.require(" y ", "x") == "y"

    def test_a_target_reads_its_kind_from_text_and_records_every_field(
        self,
    ) -> None:
        found = dataclasses.replace(Slo.target(), kind="latency", maximum=0.0)
        assert found.kind is observability.Indicator.LATENCY
        assert found.encode() == {
            "name": "prediction-latency",
            "metric": "p95_latency_ms",
            "kind": "latency",
            "maximum": 0.0,
            "window": 7,
            "samples": 2,
            "owner": "ml-on-call",
            "runbook": "https://runbooks.example/prediction-latency",
            "route": "on-call",
        }

    def test_a_blank_runbook_is_refused_by_name(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^runbook must not be empty$"
        ):
            dataclasses.replace(Slo.target(), runbook=" ")

    def test_a_negative_maximum_is_refused_word_for_word(self) -> None:
        with pytest.raises(
            errors.InputError,
            match=r"^maximum must be finite and non-negative$",
        ):
            dataclasses.replace(Slo.target(), maximum=-1.0)

    def test_the_window_ignores_samples_of_another_kind(self) -> None:
        other = dataclasses.replace(
            Slo.metric(900.0, NOW), kind=observability.Indicator.ERROR
        )
        found = slo.Assessment.evaluate(
            Slo.target(),
            (Slo.metric(100.0, EARLIER), Slo.metric(200.0, NOW), other),
            observed_at=NOW,
        )
        assert found.status is slo.Status.PASS
        assert found.samples == 2
        assert found.maximum == 200.0

    def test_a_window_above_the_maximum_is_breached(self) -> None:
        found = slo.Assessment.evaluate(
            Slo.target(),
            (Slo.metric(100.0, EARLIER), Slo.metric(300.0, NOW)),
            observed_at=NOW,
        )
        assert found.status is slo.Status.BREACHED
        assert found.remaining == 0.0
        assert found.reason == "maximum 300 exceeds 250"

    def test_too_few_samples_keep_the_evaluation_time(self) -> None:
        found = slo.Assessment.evaluate(
            Slo.target(), (Slo.metric(100.0, NOW),), observed_at=NOW
        )
        assert found.status is slo.Status.INSUFFICIENT_DATA
        assert found.observed == NOW
        assert (found.samples, found.windowed) == (1, 1)

    def test_a_future_sample_invalidates_the_window(self) -> None:
        # Enforces website/src/pages/docs/operations.astro:64.
        found = slo.Assessment.evaluate(
            Slo.target(),
            (
                Slo.metric(100.0, EARLIER),
                Slo.metric(100.0, "2026-10-21T12:00:00+00:00"),
            ),
            observed_at=NOW,
        )
        assert found.status is slo.Status.INVALID
        assert found.maximum is None
        assert (found.samples, found.windowed) == (2, 1)

    def test_an_assessment_reads_its_status_from_text(self) -> None:
        assert self.assessment(status="breached").status is slo.Status.BREACHED

    def test_an_assessment_record_names_its_observed_maximum(self) -> None:
        record = self.assessment().encode()
        assert record["maximum"] == 100.0
        assert record["remaining"] == 0.5

    @pytest.mark.parametrize(
        ("changes", "kind", "message"),
        [
            ({"target": "slo"}, errors.KindError, r"^target must be Slo$"),
            (
                {"samples": -1},
                errors.InputError,
                r"^sample counts must not be negative$",
            ),
            (
                {"windowed": 3},
                errors.InputError,
                r"^in_window_count cannot exceed sample_count$",
            ),
            (
                {"maximum": -1.0},
                errors.InputError,
                r"^observed_maximum must be finite and non-negative$",
            ),
            (
                {"remaining": 1.5},
                errors.InputError,
                r"^error_budget_remaining must be between 0 and 1$",
            ),
            ({"reason": " "}, errors.InputError, r"^reason must not be empty$"),
        ],
    )
    def test_an_assessment_refuses_word_for_word(
        self, changes, kind, message
    ) -> None:
        with pytest.raises(kind, match=message):
            self.assessment(**changes)

    def test_a_text_that_is_not_a_timestamp_is_refused_by_name(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^observed_at must be ISO-8601$"
        ):
            scmle.monitoring.observability.Evaluation.parse(
                "yesterday", "observed_at"
            )

    def test_an_untouched_error_budget_of_exactly_one_is_kept(self) -> None:
        assert self.assessment(remaining=1.0).remaining == 1.0
