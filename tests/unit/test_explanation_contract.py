"""Tests for the portable explanation evidence contract."""

import datetime
import json

import pydantic
import pytest

from scmle.contracts import explanations


class TestExplanationContract:
    """The explanation contract tests."""

    @staticmethod
    def substantiate(**overrides: object) -> explanations.Evidence:
        """Builds a valid evidence record for contract tests."""
        record: dict[str, object] = {
            "digests": {
                "model": "model-123",
                "bundle": "sha256:bundle-123",
                "payload": "input-123",
            },
            "snapshot": {
                "identifier": "customer-risk",
                "version": "2026-10-20",
                "digest": "sha256:data-123",
            },
            "lineage": {"version": 1, "fingerprint": "graph-123"},
            "method": {
                "name": "permutation_importance",
                "parameters": {"repeats": 5, "seed": 7},
            },
            "output": {"features": [{"name": "age", "importance": 0.4}]},
            "timestamp": datetime.datetime(
                2026, 10, 20, 10, 30, tzinfo=datetime.UTC
            ),
            "software": "0.1.0b1",
            "uncertainty": {"method": "bootstrap", "confidence": 0.95},
            "stability": {"method": "seed_repeat", "score": 0.98},
            "limitations": ("Associational attribution only.",),
            "caveat": "This explanation does not identify causal effects.",
            "clearance": {
                "decision": "allowed",
                "reason": "No direct identifiers are present.",
            },
            "links": (
                {
                    "relation": "evaluation",
                    "uri": "artifact://run/evaluation.json",
                },
            ),
        }
        record.update(overrides)
        return explanations.Evidence.model_validate(record)

    def test_evidence_contains_every_phase_four_binding(self):
        evidence = self.substantiate()

        record = evidence.model_dump(mode="json")

        assert record["digests"] == {
            "model": "model-123",
            "bundle": "sha256:bundle-123",
            "payload": "input-123",
        }
        assert record["snapshot"]["digest"] == "sha256:data-123"
        assert record["lineage"]["fingerprint"] == "graph-123"
        assert record["method"]["parameters"] == {"repeats": 5, "seed": 7}
        assert record["output"]["features"][0]["importance"] == 0.4
        assert record["timestamp"] == "2026-10-20T10:30:00Z"
        assert record["software"] == "0.1.0b1"
        assert record["uncertainty"]["confidence"] == 0.95
        assert record["stability"]["score"] == 0.98
        assert record["limitations"] == ["Associational attribution only."]
        assert record["caveat"].startswith("This explanation")
        assert record["clearance"]["decision"] == "allowed"
        assert record["links"][0]["uri"].startswith("artifact:")

    def test_canonical_json_is_deterministic_and_html_safe(self):
        first = self.substantiate(output={"text": "<script>&"})
        second = self.substantiate(output={"text": "<script>&"})

        serialized = first.canonize()

        assert serialized == second.canonize()
        assert "<script>" not in serialized
        assert "&" not in serialized
        assert "\\u003cscript\\u003e\\u0026" in serialized
        assert json.loads(serialized)["output"] == {"text": "<script>&"}

    def test_timestamp_is_normalized_to_utc(self):
        evidence = self.substantiate(
            timestamp=datetime.datetime(
                2026,
                10,
                20,
                12,
                30,
                tzinfo=datetime.timezone(datetime.timedelta(hours=2)),
            )
        )

        assert evidence.timestamp == datetime.datetime(
            2026, 10, 20, 10, 30, tzinfo=datetime.UTC
        )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("digests", {"model": "", "bundle": "b", "payload": "p"}),
            ("digests", {"model": "m", "bundle": "   ", "payload": "p"}),
            ("digests", {"model": "m", "bundle": "b", "payload": ""}),
            ("software", ""),
            ("caveat", ""),
            ("limitations", ()),
            ("links", ()),
            ("uncertainty", {}),
            ("stability", {}),
        ],
    )
    def test_required_fields_cannot_be_silent_or_empty(
        self, field: str, value: object
    ):
        with pytest.raises((pydantic.ValidationError, ValueError)):
            self.substantiate(**{field: value})

    def test_naive_timestamp_is_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="timezone"):
            self.substantiate(
                timestamp=datetime.datetime(2026, 10, 20, 10, 30)  # noqa: DTZ001 -- the test needs a naive timestamp
            )

    @pytest.mark.parametrize(
        "uri", ["javascript:alert(1)", "data:text/plain,secret"]
    )
    def test_unsafe_evidence_links_are_rejected(self, uri: str):
        with pytest.raises(pydantic.ValidationError, match="scheme"):
            self.substantiate(links=({"relation": "source", "uri": uri},))

    def test_non_json_output_is_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="JSON-native"):
            self.substantiate(output={"importance": object()})

    def test_non_finite_measurement_is_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="non-finite"):
            self.substantiate(uncertainty={"confidence": float("nan")})

    def test_unknown_fields_are_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="extra"):
            self.substantiate(unexpected="not part of the contract")
