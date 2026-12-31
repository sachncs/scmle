"""The coverage certificates are current, honest and cheap to re-check."""

import json
import math

from benchmarks.qualification import uncertainty_certify
from scmle.contracts import tasks
from scmle.evaluation import task_gate


class TestQualificationUncertaintyCertify:
    """The qualification uncertainty certify tests."""

    @staticmethod
    def stored() -> dict:
        return json.loads(
            uncertainty_certify.STORE_PATH.read_text(encoding="utf-8")
        )

    def test_certificates_match_the_current_code(self) -> None:
        assert uncertainty_certify.problems() == []

    def test_missing_and_stale_certificates_are_reported(self) -> None:
        assert uncertainty_certify.problems({"gates": {}}) == [
            f"{name}: no certificate" for name in uncertainty_certify.GATES
        ]
        document = self.stored()
        document["gates"]["G1"]["code_hash"] = "0" * 64
        assert uncertainty_certify.problems(document) == [
            "G1: stale (code changed since measurement)"
        ]

    def test_certification_seeds_do_not_overlap_development_seeds(self) -> None:
        document = self.stored()
        for name, entry in document["gates"].items():
            assert entry["seeds"][0] == 0, name
            assert entry["seeds"][1] < uncertainty_certify.DEV_SEED_BASE, name
        assert document["dev_seed_base"] == uncertainty_certify.DEV_SEED_BASE

    def test_gate_status_file_agrees_with_the_certificates(self) -> None:
        gates = self.stored()["gates"]
        gate = task_gate.Gate.load()
        for task in tasks.Task:
            if gate.status(task) != task_gate.PASSED:
                continue
            needed = gate.records[task.value]["gates"]
            assert needed and all(gates[g]["passed"] for g in needed), task

    def test_misses_are_published_not_hidden(self) -> None:
        gates = self.stored()["gates"]
        missed = [name for name, entry in gates.items() if not entry["passed"]]
        assert set(missed) == {"G3", "G5"}
        assert (
            gates["G5"]["familywise_false_flag"]
            > gates["G5"]["false_flag_bound"]
        )
        assert self.stored()["not_measured"]

    def test_a_small_g1_run_has_the_expected_shape(self) -> None:
        result = uncertainty_certify.gate_g1(
            40, uncertainty_certify.DEV_SEED_BASE
        )
        assert result["design"]["beta"] == [451, 50]
        assert 0.89 < result["mean"] < 0.91
        assert math.isfinite(result["ks_p"])

    def test_a_small_g13_run_reports_both_calibrations(self) -> None:
        result = uncertainty_certify.gate_g13(
            20, uncertainty_certify.DEV_SEED_BASE
        )
        assert {"entity_wise", "row_wise"} <= set(result)
