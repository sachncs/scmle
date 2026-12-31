"""The coverage claim is a hashed document fixed before the rows are read."""

import json
import types

import numpy
import pytest

from scmle.artifacts import claims_audit
from scmle.assurance import coverage_run
from scmle.assurance.custody import sealed
from scmle.contracts import signing


class FakeBundle:
    conformal = None
    quantile = types.SimpleNamespace(band=types.SimpleNamespace(scores=(0.0,)))

    def interval(self, features, coverage, method):
        from scmle.contracts import errors

        if method != "quantile":
            raise errors.ArtifactError("none")
        import pandas

        return pandas.DataFrame(
            {"lower": numpy.full(len(features), -1e9), "upper": 1e9}
        )


KEY = "k"


STEP = "coverage claim: registered before the rows were read"


class TestCoverageClaim:
    """The coverage claim tests."""

    @staticmethod
    def make_claim(**overrides):
        values = {
            "task": "regression",
            "levels": (0.5, 0.9),
            "tolerance": 0.02,
            "split": "abc",
            "charter": None,
        }
        values.update(overrides)
        task = values.pop("task")
        served = coverage_run.Served.find(task)
        return None if served is None else served.claim(task, **values)

    def test_the_claim_names_levels_methods_and_the_rule_and_hashes_stably(
        self,
    ):
        claim = self.make_claim()

        assert claim["levels"] == [0.5, 0.9]
        assert claim["methods"] == ["residual", "cv_plus", "quantile"]
        assert claim["tolerance"] == 0.02
        assert claim["rows_read"] == "once, by the final evaluation"
        assert signing.Signer.digest(claim) == signing.Signer.digest(
            self.make_claim()
        )
        assert signing.Signer.digest(claim) != signing.Signer.digest(
            self.make_claim(levels=(0.5, 0.95))
        )

    def test_classification_claims_name_set_modes(self):
        claim = self.make_claim(task="binary_classification")
        assert claim["methods"] == ["pooled", "class_conditional"]

    def test_a_task_without_intervals_has_no_claim(self):
        assert self.make_claim(task="ranking") is None

    def test_the_report_carries_the_hash_of_the_claim(self):
        import pandas

        features = pandas.DataFrame({"a": range(40)})
        report = coverage_run.Served.report(
            FakeBundle(), features, numpy.zeros(40), (0.5,), digest="f" * 64
        )
        assert report["claim_sha256"] == "f" * 64

    @staticmethod
    def run_folder(tmp_path, order=("coverage_claim_registered",)):
        claim = TestCoverageClaim.make_claim()
        (tmp_path / "coverage_claim.json").write_text(json.dumps(claim))
        report = {"claim_sha256": signing.Signer.digest(claim), "methods": {}}
        (tmp_path / "coverage_report.json").write_text(json.dumps(report))
        log = sealed.Journal(tmp_path / claims_audit.CUSTODY_FILE, KEY)
        for event in order:
            log.append(
                "final_test",
                event,
                "scmle.coverage",
                {"sha256": signing.Signer.digest(claim)},
            )
        return claim

    def test_a_consistent_claim_verifies(self, tmp_path):
        self.run_folder(tmp_path)
        found = claims_audit.Audit(tmp_path, key=KEY).corroborate()
        assert found.status == "pass"

    def test_an_edited_claim_fails(self, tmp_path):
        self.run_folder(tmp_path)
        claim = self.make_claim(levels=(0.5, 0.6))
        (tmp_path / "coverage_claim.json").write_text(json.dumps(claim))
        found = claims_audit.Audit(tmp_path, key=KEY).corroborate()
        assert found.status == "fail"
        assert (
            "coverage_claim.json: differs from the registered hash"
            in found.detail
        )

    def test_a_report_for_another_claim_fails(self, tmp_path):
        self.run_folder(tmp_path)
        (tmp_path / "coverage_report.json").write_text(
            json.dumps({"claim_sha256": "0" * 64})
        )
        found = claims_audit.Audit(tmp_path, key=KEY).corroborate()
        assert found.status == "fail"
        assert "coverage_report.json: names another claim" in found.detail

    def test_a_report_without_a_registration_fails(self, tmp_path):
        self.run_folder(tmp_path, order=("other",))
        found = claims_audit.Audit(tmp_path, key=KEY).corroborate()
        assert found.status == "fail"
        assert "no registration" in found.detail

    def test_no_coverage_files_means_no_step(self, tmp_path):
        assert claims_audit.Audit(tmp_path, key=KEY).corroborate() is None

    @pytest.mark.parametrize("extra", [1])
    def test_two_registrations_fail(self, tmp_path, extra):
        self.run_folder(tmp_path, order=("coverage_claim_registered",) * 2)
        assert (
            claims_audit.Audit(tmp_path, key=KEY).corroborate().status == "fail"
        )
