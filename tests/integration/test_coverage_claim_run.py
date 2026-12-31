"""A run registers its coverage claim before the final rows are read."""

import json
import pathlib

import support
from test_decision_reports_run import DecisionReportsRun

from scmle.artifacts import claims_audit
from scmle.contracts import signing

ON_C = "coverage claim on C: registered, recomputed, status matches"


class TestCoverageClaimRun:
    """The coverage claim run tests."""

    @staticmethod
    def read(folder, name):
        return json.loads((folder / name).read_text())

    @staticmethod
    def kinds(folder):
        lines = (folder / "events.jsonl").read_text().splitlines()
        return [json.loads(line)["kind"] for line in lines]

    def test_the_claim_is_hashed_and_registered_before_the_test_rows_open(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:81.
        result = DecisionReportsRun.run(tmp_path, plan=False)
        folder = pathlib.Path(result.directory)

        claim = self.read(folder, "coverage_claim.json")
        report = self.read(folder, "coverage_report.json")
        sha = signing.Signer.digest(claim)
        assert report["claim_sha256"] == sha == signing.Signer.digest(claim)
        order = self.kinds(folder)
        assert order.index("coverage.registered") < order.index("test.opened")
        assert order.index("test.opened") < order.index("coverage.reported")
        log = (folder / "custody_log.jsonl").read_text()
        assert '"coverage_claim_registered"' in log and sha in log
        found = {
            f.name: f
            for f in claims_audit.Audit(folder).verify().findings
            if f.name.startswith("coverage claim")
        }
        assert (
            found["coverage claim: registered before the rows were read"].status
            == "pass"
        )

    def test_a_run_without_a_charter_writes_the_claim_too(self, tmp_path):
        import numpy
        import pandas

        rng = numpy.random.default_rng(0)
        x = rng.normal(size=400)
        frame = pandas.DataFrame({"x": x, "y": 2 * x + rng.normal(size=400)})
        result = support.make_project(
            frame, "y", budget=120, directory=tmp_path / "out"
        ).run()
        folder = pathlib.Path(result.directory)

        claim = self.read(folder, "coverage_claim.json")
        assert claim["task"] == "regression"
        assert self.read(folder, "coverage_report.json")["claim_sha256"] == (
            signing.Signer.digest(claim)
        )
        order = self.kinds(folder)
        assert order.index("coverage.registered") < order.index("test.opened")

    def test_declared_slices_are_in_the_claim_and_flagged_by_the_margin(
        self, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:81.
        # Enforces website/src/pages/docs/artifacts.astro:61.
        from scmle.assurance.charter import uncertainty

        result = DecisionReportsRun.run(
            tmp_path,
            plan=False,
            uncertainty=uncertainty.Uncertainty(
                limit=None, slices=("grp", "z", "ghost")
            ),
        )
        folder = pathlib.Path(result.directory)

        claim = self.read(folder, "coverage_claim.json")
        assert claim["slice_columns"] == ["grp", "z", "ghost"]
        report = self.read(folder, "coverage_report.json")
        method = next(iter(report["methods"].values()))
        level = method["0.9"]["declared_slices"]
        assert level["ghost"]["status"] == "not_assessable"
        assert {s["slice"] for s in level["grp"]["slices"]} <= {"a", "b"}
        assert {s["slice"] for s in level["z"]["slices"]} <= {
            "band 1",
            "band 2",
            "band 3",
            "band 4",
        }
        assert level["grp"]["flag_gate"]["status"] in ("gating", "descriptive")
        assert all("flag" in s for s in level["grp"]["slices"])
        assert "by_slice" not in method["0.9"]

    @staticmethod
    def confirmation_run(tmp_path):
        from scmle.assurance.charter import uncertainty

        return DecisionReportsRun.run(
            tmp_path,
            plan=False,
            uncertainty=uncertainty.Uncertainty(
                limit=None, slices=(), confirmatory=True
            ),
        )

    @staticmethod
    def finding(folder, name):
        return next(
            f
            for f in claims_audit.Audit(folder).verify().findings
            if f.name == name
        )

    def test_the_coverage_claim_is_tested_once_on_c_after_the_model_is_frozen(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:81.
        # Enforces website/src/pages/docs/artifacts.astro:62.
        # Enforces website/src/pages/docs/causal-decision.astro:76.
        # Enforces website/src/pages/docs/qualification.astro:72.
        result = self.confirmation_run(tmp_path)
        folder = pathlib.Path(result.directory)

        document = self.read(folder, "coverage_confirmation.json")
        assert document["claim_id"] == "coverage_nominal"
        assert document["status"] in ("confirmed", "unverified")
        assert document["rows"] > 0 and document["alpha"] == 0.05
        claim = self.read(folder, "coverage_claim.json")
        assert document["coverage_claim_sha256"] == signing.Signer.digest(claim)
        registered = self.read(folder, "confirmed_claims.json")[
            "registered_claims"
        ]
        assert registered["coverage_nominal"]["status"] == document["status"]
        assert registered["coverage_nominal"]["kind"] == "coverage"
        order = self.kinds(folder)
        assert order.count("ledger.completed") == 1
        assert order.index("ledger.deferred") < order.index(
            "coverage.registered"
        )
        assert order.index("coverage.registered") < order.index(
            "ledger.completed"
        )
        assert self.finding(folder, ON_C).status == "pass"
        assert self.finding(
            folder, "registered claims: files hash to the sealed ledger"
        )

    def test_an_edited_confirmation_document_fails_the_verification(
        self, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:81.
        result = self.confirmation_run(tmp_path)
        folder = pathlib.Path(result.directory)
        path = folder / "coverage_confirmation.json"
        document = json.loads(path.read_text())
        document["covered"] = document["rows"]
        path.write_text(json.dumps(document))

        assert self.finding(folder, ON_C).status == "fail"

    def test_without_the_flag_c_is_not_held_back_for_coverage(self, tmp_path):
        result = DecisionReportsRun.run(tmp_path, plan=False)
        folder = pathlib.Path(result.directory)

        assert not (folder / "coverage_confirmation.json").exists()
        assert "ledger.deferred" not in self.kinds(folder)
