"""Release findings, tallies, verdicts and the independent gates."""

import json
import math

import pytest

from scmle.contracts import errors
from scmle.contracts import evidence
from scmle.evaluation.release import finding
from scmle.evaluation.release import guard
from scmle.evaluation.release import verdict


class TestUnitRelease:
    """The unit release tests."""

    @staticmethod
    def make(
        kind=finding.Kind.METRIC,
        name="auc",
        passed=True,
        blocking=True,
        **extra,
    ):
        return finding.Finding(
            kind=kind,
            name=name,
            passed=passed,
            blocking=blocking,
            reason=f"{name} reason",
            **extra,
        )

    @staticmethod
    def clean():
        return verdict.Verdict(
            task="binary",
            policy=1,
            passed=True,
            findings=(TestUnitRelease.make(),),
            reasons=(),
        )

    def test_the_kinds_and_readiness_values_are_stable(self):
        assert [k.value for k in finding.Kind] == [
            "diagnostic",
            "evidence",
            "explanation",
            "fairness",
            "gate",
            "input",
            "metric",
            "reliability",
            "security",
        ]
        assert finding.Readiness.READY == "ready"
        assert finding.Readiness.BLOCKED == "blocked"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (3, 3.0),
            (2.5, 2.5),
            (True, None),
            ("1", None),
            (math.inf, None),
            (math.nan, None),
            (None, None),
            (0, 0.0),
        ],
    )
    def test_a_finite_real_reads_only_finite_non_bool_numbers(
        self, value, expected
    ):
        assert finding.Finding.parse(value) == expected

    def test_a_quantify_converts_numbers_and_keeps_text_and_none(self):
        assert finding.Finding.quantify("x", 2) == 2.0
        assert isinstance(finding.Finding.quantify("x", 2), float)
        assert finding.Finding.quantify("x", "text") == "text"
        assert finding.Finding.quantify("x", None) is None

    def test_a_quantify_rejects_bools_infinities_and_other_types(self):
        with pytest.raises(errors.KindError, match=r"^field must not be bool$"):
            finding.Finding.quantify("field", False)
        with pytest.raises(errors.InputError, match=r"^field must be finite$"):
            finding.Finding.quantify("field", math.inf)
        with pytest.raises(
            errors.KindError, match=r"^field must be numeric, text, or None$"
        ):
            finding.Finding.quantify("field", [1])

    def test_a_finding_serialises_only_present_values(self):
        item = self.make(observed=1, expected="x", evidence=("e1", "e2"))
        assert item.observed == 1.0
        assert item.encode() == {
            "kind": "metric",
            "name": "auc",
            "passed": True,
            "blocking": True,
            "reason": "auc reason",
            "evidence": ["e1", "e2"],
            "observed": 1.0,
            "expected": "x",
        }
        assert "observed" not in self.make().encode()
        assert "expected" not in self.make().encode()

    @pytest.mark.parametrize(
        ("arguments", "error", "message"),
        [
            (
                ("metric", "n", True, True, "r"),
                errors.KindError,
                "kind must be Kind",
            ),
            (
                (finding.Kind.METRIC, " ", True, True, "r"),
                errors.InputError,
                "name must not be empty",
            ),
            (
                (finding.Kind.METRIC, 3, True, True, "r"),
                errors.InputError,
                "name must not be empty",
            ),
            (
                (finding.Kind.METRIC, "n", 1, True, "r"),
                errors.KindError,
                "passed must be bool",
            ),
            (
                (finding.Kind.METRIC, "n", True, 0, "r"),
                errors.KindError,
                "blocking must be bool",
            ),
            (
                (finding.Kind.METRIC, "n", True, True, " "),
                errors.InputError,
                "reason must not be empty",
            ),
            (
                (finding.Kind.METRIC, "n", True, True, None),
                errors.InputError,
                "reason must not be empty",
            ),
        ],
    )
    def test_a_malformed_finding_is_rejected(self, arguments, error, message):
        with pytest.raises(error, match=rf"^{message}$"):
            finding.Finding(
                **dict(
                    zip(
                        ("kind", "name", "passed", "blocking", "reason"),
                        arguments,
                        strict=False,
                    )
                )
            )

    def test_a_finding_rejects_malformed_evidence(self):
        with pytest.raises(errors.KindError, match=r"evidence must be a tuple"):
            self.make(evidence=["a"])
        with pytest.raises(errors.InputError, match=r"non-empty strings"):
            self.make(evidence=("a", " "))
        with pytest.raises(errors.InputError, match=r"non-empty strings"):
            self.make(evidence=(1,))
        with pytest.raises(
            errors.InputError, match=r"must not contain duplicates"
        ):
            self.make(evidence=("a", "a"))
        with pytest.raises(
            errors.InputError, match=r"^observed must be finite$"
        ):
            self.make(observed=math.nan)
        with pytest.raises(
            errors.KindError, match=r"^expected must not be bool$"
        ):
            self.make(expected=True)

    def test_a_tally_serialises_blocking_failures_as_blockers(self):
        assert finding.Tally(
            total=3, passed=2, failed=1, blocking=2, failures=1
        ).encode() == {
            "total": 3,
            "passed": 2,
            "failed": 1,
            "blocking": 2,
            "blockers": 1,
        }

    @pytest.mark.parametrize(
        ("counts", "error", "message"),
        [
            (
                (1, 1, 0, 0, True),
                errors.KindError,
                "blocking_failures must be a non-negative integer",
            ),
            (
                (1.0, 1, 0, 0, 0),
                errors.KindError,
                "total must be a non-negative integer",
            ),
            (
                (0, 1, -1, 0, 0),
                errors.InputError,
                "failed must be a non-negative integer",
            ),
            (
                (2, 1, 0, 0, 0),
                errors.InputError,
                "total must equal passed plus failed",
            ),
            (
                (1, 1, 0, 2, 0),
                errors.InputError,
                "blocking must not exceed total",
            ),
            (
                (2, 1, 1, 2, 2),
                errors.InputError,
                "blocking_failures must not exceed failed",
            ),
            (
                (2, 0, 2, 1, 2),
                errors.InputError,
                "blocking_failures must not exceed blocking",
            ),
        ],
    )
    def test_an_inconsistent_tally_is_rejected(self, counts, error, message):
        with pytest.raises(error, match=rf"^{message}$"):
            finding.Tally(
                **dict(
                    zip(
                        ("total", "passed", "failed", "blocking", "failures"),
                        counts,
                        strict=False,
                    )
                )
            )

    def test_a_tally_accepts_the_boundary_counts(self):
        assert (
            finding.Tally(
                total=2, passed=0, failed=2, blocking=2, failures=2
            ).failures
            == 2
        )
        assert (
            finding.Tally(
                total=0, passed=0, failed=0, blocking=0, failures=0
            ).total
            == 0
        )

    def test_tallies_reject_bools_non_integers_and_negatives(self):
        finding.Tally.check({"a": 0, "b": 5})
        with pytest.raises(
            errors.KindError, match=r"^a must be a non-negative integer$"
        ):
            finding.Tally.check({"a": False})
        with pytest.raises(
            errors.KindError, match=r"^a must be a non-negative integer$"
        ):
            finding.Tally.check({"a": "1"})
        with pytest.raises(
            errors.InputError, match=r"^b must be a non-negative integer$"
        ):
            finding.Tally.check({"a": 0, "b": -1})

    @staticmethod
    def every_kind():
        return {
            kind.value: finding.Tally(
                total=0, passed=0, failed=0, blocking=0, failures=0
            )
            for kind in finding.Kind
        }

    def test_an_exhaustive_mapping_must_cover_every_kind_with_tallies(self):
        verdict.Scorecard.exhaustive(self.every_kind())
        with pytest.raises(errors.KindError, match=r"must be a mapping"):
            verdict.Scorecard.exhaustive([])
        partial = self.every_kind()
        partial.pop("metric")
        with pytest.raises(
            errors.InputError, match=r"must contain every finding kind"
        ):
            verdict.Scorecard.exhaustive(partial)
        wrong = self.every_kind()
        wrong["metric"] = {}
        with pytest.raises(
            errors.KindError, match=r"must map strings to Tally"
        ):
            verdict.Scorecard.exhaustive(wrong)

    @staticmethod
    def mixed():
        blocker = TestUnitRelease.make(
            name="auc",
            passed=False,
            observed=0.5,
            expected=0.7,
            evidence=("a",),
        )
        warning = TestUnitRelease.make(
            finding.Kind.FAIRNESS, "gap", passed=False, blocking=False
        )
        fine = TestUnitRelease.make(
            finding.Kind.INPUT, "rows", passed=True, blocking=False
        )
        return verdict.Verdict(
            task="binary",
            policy=2,
            passed=False,
            findings=(blocker, warning, fine),
            reasons=("auc reason",),
        )

    def test_a_verdict_serialises_to_the_current_layout(self):
        record = self.mixed().encode()
        assert record["task"] == "binary"
        assert record["policy"] == 2
        assert record["passed"] is False
        assert record["blocked"] is True
        assert record["blockers"] == ["auc reason"]
        assert [f["name"] for f in record["findings"]] == ["auc", "gap", "rows"]
        readiness = record["readiness"]
        assert readiness["status"] == "blocked"
        assert readiness["blockers"] == 1
        assert readiness["warnings"] == 1
        assert readiness["findings"] == {
            "total": 3,
            "passed": 1,
            "failed": 2,
            "blocking": 1,
        }
        assert readiness["kinds"]["metric"] == {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "blocking": 1,
            "blockers": 1,
        }
        assert readiness["kinds"]["fairness"] == {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "blocking": 0,
            "blockers": 0,
        }
        assert readiness["kinds"]["input"] == {
            "total": 1,
            "passed": 1,
            "failed": 0,
            "blocking": 0,
            "blockers": 0,
        }
        assert list(readiness["kinds"]) == sorted(k.value for k in finding.Kind)

    def test_a_verdict_canonical_form_is_compact_sorted_json(self):
        outcome = self.mixed()
        text = outcome.canonize()
        assert json.loads(text) == outcome.encode()
        assert ", " not in text and ": " not in text
        assert text == json.dumps(
            outcome.encode(), sort_keys=True, separators=(",", ":")
        )
        card = outcome.tally()
        assert json.loads(card.canonize()) == card.encode()
        assert card.canonize().startswith('{"blockers":1,')

    def test_a_tally_of_a_clean_verdict_is_ready(self):
        card = self.clean().tally()
        assert card.status is finding.Readiness.READY
        assert card.total_findings == 1
        assert card.passed_findings == 1
        assert card.findings == 1
        assert card.failures == 0
        assert card.warnings == 0
        with pytest.raises(TypeError):
            card.kinds["metric"] = None
        assert not self.clean().blocked

    @pytest.mark.parametrize(
        ("arguments", "error", "message"),
        [
            (
                (" ", 1, True, (), ()),
                errors.InputError,
                "task must not be empty",
            ),
            (
                ("t", -1, True, (), ()),
                errors.InputError,
                "policy_schema_version must not be negative",
            ),
            (("t", 1, 1, (), ()), errors.KindError, "passed must be bool"),
            (
                ("t", 1, True, [], ()),
                errors.KindError,
                "findings must be a tuple",
            ),
            (
                ("t", 1, True, ("x",), ()),
                errors.KindError,
                "findings must contain Finding values",
            ),
            (
                ("t", 1, True, (), []),
                errors.KindError,
                "blocking_reasons must be a tuple",
            ),
            (
                ("t", 1, True, (), ("r",)),
                errors.InputError,
                "blocking_reasons do not match findings",
            ),
            (
                ("t", 1, False, (), ()),
                errors.InputError,
                "passed does not match blocking findings",
            ),
        ],
    )
    def test_an_inconsistent_verdict_is_rejected(
        self, arguments, error, message
    ):
        with pytest.raises(error, match=rf"^{message}$"):
            verdict.Verdict(
                **dict(
                    zip(
                        ("task", "policy", "passed", "findings", "reasons"),
                        arguments,
                        strict=False,
                    )
                )
            )

    @staticmethod
    def scorecard(**changes):
        values = {
            "task": "t",
            "policy": 0,
            "status": finding.Readiness.READY,
            "total_findings": 0,
            "passed_findings": 0,
            "failed_findings": 0,
            "findings": 0,
            "failures": 0,
            "warnings": 0,
            "kinds": TestUnitRelease.every_kind(),
        }
        values.update(changes)
        return verdict.Scorecard(**values)

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            ({"task": ""}, errors.InputError, "task must not be empty"),
            (
                {"policy": True},
                errors.InputError,
                "policy_schema_version must be non-negative",
            ),
            (
                {"policy": -1},
                errors.InputError,
                "policy_schema_version must be non-negative",
            ),
            ({"status": "ready"}, errors.KindError, "status must be Readiness"),
            (
                {"total_findings": 1},
                errors.InputError,
                "total_findings must equal passed plus failed",
            ),
            (
                {"total_findings": 1, "failed_findings": 1},
                errors.InputError,
                "failed_findings must equal blocking plus non-blocking failures",
            ),
            (
                {
                    "total_findings": 1,
                    "failed_findings": 1,
                    "failures": 1,
                    "status": finding.Readiness.BLOCKED,
                },
                errors.InputError,
                "blocking_failures must not exceed blocking_findings",
            ),
            (
                {"status": finding.Readiness.BLOCKED},
                errors.InputError,
                "status does not match blocking_failures",
            ),
            (
                {"total_findings": 1, "passed_findings": 1},
                errors.InputError,
                "aggregate counts do not match counts_by_kind",
            ),
        ],
    )
    def test_an_inconsistent_scorecard_is_rejected(
        self, changes, error, message
    ):
        with pytest.raises(error, match=rf"^{message}$"):
            self.scorecard(**changes)

    def test_a_scorecard_requires_every_kind(self):
        with pytest.raises(errors.InputError, match=r"every finding kind"):
            self.scorecard(kinds={})

    def test_a_fault_gate_passes_only_a_completed_unblocked_plan(self):
        outcome = self.clean()
        plan = {"execution_status": "passed", "release_blocked": False}
        assert guard.Faults(plan=plan).check(outcome) is outcome

    @pytest.mark.parametrize(
        ("plan", "observed"),
        [
            (None, "missing"),
            ({"execution_status": "passed", "release_blocked": 0}, "passed"),
            (
                {"execution_status": "failed", "release_blocked": False},
                "failed",
            ),
            ({}, "None"),
        ],
    )
    def test_a_fault_gate_blocks_incomplete_evidence(self, plan, observed):
        blocked = guard.Faults(plan=plan).check(self.clean())
        assert blocked.passed is False
        added = next(f for f in blocked.findings if f.name == "fault_injection")
        assert added.kind is finding.Kind.RELIABILITY
        assert added.blocking is True and added.passed is False
        assert added.observed == observed
        assert (
            added.expected
            == "execution_status=passed and release_blocked=false"
        )
        assert added.evidence == ("fault_injection_plan.json",)
        assert blocked.reasons == (
            "fault-injection recovery evidence is not complete; release blocked",
        )
        assert [f.kind for f in blocked.findings] == [
            finding.Kind.METRIC,
            finding.Kind.RELIABILITY,
        ]

    def test_the_gates_reject_a_non_verdict(self):
        for call in (
            lambda: guard.Faults(plan={}).check({}),
            lambda: guard.Attestation(record={}, verified=True).check({}),
            lambda: guard.Countersignature(index=None, verified=True).check({}),
        ):
            with pytest.raises(
                errors.KindError, match=r"^outcome must be Verdict$"
            ):
                call()

    @staticmethod
    def signed(value="abc", algorithm="hmac-sha256"):
        return {"signature": {"algorithm": algorithm, "value": value}}

    def test_a_certificate_gate_passes_a_verified_signature(self):
        outcome = self.clean()
        assert (
            guard.Attestation(record=self.signed(), verified=True).check(
                outcome
            )
            is outcome
        )

    @pytest.mark.parametrize(
        ("record", "verified", "observed"),
        [
            (signed(), False, "invalid"),
            (signed(), 1, "signed"),
            (signed(value=" "), True, "signed"),
            (signed(value=5), True, "signed"),
            (signed(algorithm="sha1"), True, "signed"),
            ({}, True, "unsigned"),
            (None, True, "unsigned"),
        ],
    )
    def test_a_certificate_gate_blocks_a_bad_signature(
        self, record, verified, observed
    ):
        blocked = guard.Attestation(record=record, verified=verified).check(
            self.clean()
        )
        added = next(
            f for f in blocked.findings if f.name == "release_attestation"
        )
        assert blocked.blocked
        assert added.kind is finding.Kind.SECURITY
        assert added.observed == observed
        assert added.expected == "verified hmac-sha256 attestation signature"
        assert added.evidence == ("release_attestation.json",)
        assert blocked.reasons == (
            "release attestation is missing or invalid; release blocked",
        )

    def test_a_countersign_gate_passes_a_verified_signed_index(self):
        outcome = self.clean()
        index = evidence.Index(signature="sig")
        assert (
            guard.Countersignature(index=index, verified=True).check(outcome)
            is outcome
        )

    @pytest.mark.parametrize(
        ("index", "verified", "observed"),
        [
            (evidence.Index(signature="sig"), False, "invalid"),
            (evidence.Index(), True, "unsigned"),
            (None, True, "unsigned"),
        ],
    )
    def test_a_countersign_gate_blocks_a_bad_index(
        self, index, verified, observed
    ):
        blocked = guard.Countersignature(index=index, verified=verified).check(
            self.clean()
        )
        added = next(
            f for f in blocked.findings if f.name == "release_evidence"
        )
        assert blocked.blocked
        assert added.observed == observed
        assert added.expected == "verified hmac-sha256 evidence index signature"
        assert added.evidence == ("release_evidence.json",)
        assert blocked.policy == 1
        assert blocked.task == "binary"

    def test_the_gates_sort_findings_by_kind_name_and_reason(self):
        outcome = verdict.Verdict(
            task="binary",
            policy=1,
            passed=True,
            findings=(
                self.make(finding.Kind.SECURITY, "zz"),
                self.make(finding.Kind.DIAGNOSTIC, "aa"),
            ),
            reasons=(),
        )
        blocked = guard.Attestation(record=None, verified=True).check(outcome)
        assert [(f.kind.value, f.name) for f in blocked.findings] == [
            ("diagnostic", "aa"),
            ("security", "release_attestation"),
            ("security", "zz"),
        ]
