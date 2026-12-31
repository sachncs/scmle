"""Wiring of the robustness checks onto the exploration set, and their reports."""

import copy
import json

import numpy
import pandas
import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import qualify
from scmle.assurance.robustness import report
from scmle.assurance.robustness import stability

RICH = (
    contracts.Choice(
        name="imputation", options=("median", "complete_case"), default="median"
    ),
    contracts.Choice(
        name="outlier_rule",
        options=("none", "winsorize", "iqr_drop"),
        default="none",
    ),
    contracts.Choice(
        name="inclusion",
        options=("all", "first_half", "second_half"),
        default="all",
    ),
)


class RobustnessQualify:
    """Fixtures and helpers the robustness qualify tests share."""

    @staticmethod
    def world(rows=300, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "g": rng.choice(["u", "v"], rows),
            }
        )
        codes = pandas.Series(
            frame["a"] * 0.8 + rng.normal(size=rows), name="y"
        )
        return frame, codes

    @staticmethod
    def run(frame, codes, tmp_path, **options):
        base = {
            "survivors": ["a"],
            "multiclass": False,
            "choices": RICH,
            "seed": 1,
            "permutations": 20,
            "candidates": ["a", "b", "g"],
            "directory": tmp_path,
        }
        base.update(options)
        return qualify.Stage(features=frame, codes=codes, **base).run()


class TestRobustnessQualify:
    """The robustness qualify tests."""

    def test_a_missing_store_is_descriptive_and_the_survivor_is_assessed(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)

        assert found.store_note and "descriptive" in found.store_note
        assert found.gate is certificates.Authority.DESCRIPTIVE
        assert found.classifier is certificates.Authority.DESCRIPTIVE
        (finding,) = found.findings
        assert finding.name == "a" and finding.status == stability.STABLE
        assert len(finding.specs) == 12 and found.grid.total == 18
        assert found.fragile == ()

    def test_the_shipped_certificates_are_found_from_a_checkout(self):
        frame, codes = RobustnessQualify.world()
        found = qualify.Stage(
            features=frame,
            codes=codes,
            survivors=[],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
        ).run()
        assert found.store_note == ""
        assert found.classifier is certificates.Authority.GATING
        assert found.gate is certificates.Authority.GATING

    def test_nothing_to_vary_or_nothing_found_gives_a_reason_not_a_verdict(
        self,
        tmp_path,
    ):
        frame, codes = RobustnessQualify.world()
        default = (
            contracts.Choice(
                name="imputation", options=("median", "mice"), default="median"
            ),
        )
        few = RobustnessQualify.run(frame, codes, tmp_path, choices=default)
        assert few.findings == () and "specification" in few.stability_note
        assert any("mice" in note for note in few.notes)
        empty = RobustnessQualify.run(frame, codes, tmp_path, survivors=[])
        assert empty.findings == () and "survived" in empty.stability_note
        many = RobustnessQualify.run(frame, codes, tmp_path, multiclass=True)
        assert many.findings == () and "classes" in many.stability_note

    def test_only_the_first_findings_are_assessed_and_the_cap_is_said(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(qualify, "MAX_FINDINGS", 3)
        frame, codes = RobustnessQualify.world(rows=120)
        names = [f"n{k}" for k in range(qualify.MAX_FINDINGS + 2)]
        rng = numpy.random.default_rng(3)
        wide = pandas.concat(
            [
                pandas.DataFrame(
                    rng.normal(size=(120, len(names))), columns=names
                ),
                frame,
            ],
            axis=1,
        )
        found = RobustnessQualify.run(
            wide, codes, tmp_path, survivors=names, candidates=["a"]
        )
        assert len(found.findings) == qualify.MAX_FINDINGS
        assert any("first 3 of 5" in note for note in found.notes)

    def test_no_reference_is_unverifiable_and_a_reference_is_tested(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        none = RobustnessQualify.run(frame, codes, tmp_path)
        assert none.shift.status.value == "unverifiable"
        reference = frame.copy()
        reference["a"] += 2.0
        shifted = RobustnessQualify.run(
            frame, codes, tmp_path, reference=reference
        )
        assert shifted.shift.status.value == "fail"
        same = RobustnessQualify.run(
            frame, codes, tmp_path, reference=RobustnessQualify.world(seed=5)[0]
        )
        assert same.shift.status.value == "pass"

    def test_subgroup_coverage_uses_the_reference_shares_when_there_is_one(
        self,
        tmp_path,
    ):
        frame, codes = RobustnessQualify.world()
        without = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["g", "missing"]
        )
        assert {r.status.value for r in without.coverage} == {"unverifiable"}
        reference = frame.copy()
        reference["g"] = "u"
        withref = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["g"], reference=reference
        )
        assert {r.level: r.status.value for r in withref.coverage}[
            "v"
        ] == "fail"

    def test_the_forward_check_is_not_run_in_a_run_and_says_why(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        plain = RobustnessQualify.run(frame, codes, tmp_path)
        assert (
            plain.forward.status == "skipped"
            and "temporal" in plain.forward.reason
        )
        timed = RobustnessQualify.run(frame, codes, tmp_path, temporal=True)
        assert timed.forward.status == "skipped"
        assert (
            "final test set" in timed.forward.reason
            and not timed.forward.opened
        )

    def test_the_reports_validate_and_carry_the_curve_and_attribution(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        stability_document = json.loads(
            json.dumps(report.Stability(found=found).encode(), allow_nan=False)
        )
        shift_document = json.loads(
            json.dumps(report.Shift(found=found).encode(), allow_nan=False)
        )
        report.Stability.check(stability_document)
        report.Shift.check(shift_document)
        assert stability_document["status"] == "evaluated"
        assert stability_document["counts"]["stable"] == 1
        finding = stability_document["findings"][0]
        assert finding["specs"] and finding["attribution"] and finding["curve"]
        assert shift_document["status"] == "unverifiable"
        assert shift_document["periods"] == {
            "status": "unverifiable",
            "reason": "the data have no time column",
            "column": None,
            "periods": [],
        }

    def test_validators_reject_missing_keys_wrong_versions_and_unearned_passes(
        self,
        tmp_path,
    ):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        good = report.Stability(found=found).encode()
        for key in ("findings", "rule", "guarantee"):
            broken = {k: v for k, v in good.items() if k != key}
            with pytest.raises(ValueError, match="missing"):
                report.Stability.check(broken)
        with pytest.raises(ValueError, match="schema_version"):
            report.Stability.check({**good, "schema_version": 9})
        with pytest.raises(ValueError, match="status"):
            report.Stability.check({**good, "status": "great"})
        odd = copy.deepcopy(good)
        odd["findings"][0]["status"] = "robust"
        with pytest.raises(ValueError, match="finding"):
            report.Stability.check(odd)
        shifted = report.Shift(found=found).encode()
        with pytest.raises(ValueError, match="pass needs"):
            report.Shift.check({**shifted, "status": "pass"})
        with pytest.raises(ValueError, match="status"):
            report.Shift.check({**shifted, "status": "ok"})
        with pytest.raises(ValueError, match="missing"):
            report.Shift.check({"schema_version": 1})

    def test_a_stability_report_without_findings_says_why(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path, survivors=[])
        document = report.Stability(found=found).encode()
        assert document["status"] == "not_evaluated"
        assert document["reason"] == found.stability_note
        report.Stability.check(document)
