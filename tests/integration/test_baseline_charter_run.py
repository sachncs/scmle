"""The framing baseline claim in a charter run: frozen on X, tested once on C."""

import json
import pathlib

import numpy
import pandas
import pytest
import support

from scmle import cli
from scmle.artifacts import claims_audit
from scmle.assurance.charter import sealing
from scmle.assurance.framing import costs
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts

KEY = "baseline-key"


class TestBaselineCharterRun:
    """The baseline charter run tests."""

    @staticmethod
    def frame(seed=0, rows=1100, groups=140, selective=False):
        rng = numpy.random.default_rng(seed)
        x1, x2 = rng.normal(size=rows), rng.normal(size=rows)
        p = 1 / (1 + numpy.exp(-(1.5 * x1 + 0.5 * x2 - 1.0)))
        y = (rng.uniform(size=rows) < p).astype(float)
        current = (rng.uniform(size=rows) < 0.5).astype(float)
        table = pandas.DataFrame(
            {
                "x1": x1,
                "x2": x2,
                "entity": rng.integers(0, groups, rows).astype(str),
                "current": current,
                "y": y,
            }
        )
        if selective:
            hidden = (current == 0) & (rng.uniform(size=rows) < 0.6)
            table.loc[hidden, "y"] = numpy.nan
        return table

    @staticmethod
    def charter_file(tmp_path, sources=None):
        kinds = sources or (costs.Basis.HUMAN,) * 4
        model = costs.Tariff(
            c_00=0.0,
            c_01=1.0,
            c_10=1.0,
            c_11=0.0,
            low=0.35,
            high=0.5,
            sources=kinds,
            basis=costs.Basis.HUMAN,
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(effect=0.5, quota=3, costs=model),
            signing_key=KEY,
        )
        return path

    @staticmethod
    def run(table, tmp_path, charter, **kwargs):
        return support.make_project(
            table,
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=charter,
            group="entity",
            baseline="current",
            **kwargs,
        ).run()

    @staticmethod
    def read(result, name):
        return json.loads((pathlib.Path(result.directory) / name).read_text())

    @pytest.mark.usefixtures("certified")
    def test_the_claim_is_registered_by_hash_and_tested_once_on_c(
        self, tmp_path
    ):
        result = self.run(self.frame(), tmp_path, self.charter_file(tmp_path))

        report = self.read(result, "baseline_report.json")
        assert report["status"] in {"issued", "not_shown"}
        assert len(report["endpoints"]) == 2
        claims = self.read(result, "confirmed_claims.json")
        entry = claims["registered_claims"]["baseline_vs_current_process"]
        assert entry["kind"] == "baseline"
        assert entry["sha256"] == report["digests"]["registration"]
        ledger = scmle.assurance.ledger.ledger.Ledger.load(
            pathlib.Path(result.directory)
            / scmle.assurance.ledger.ledger.FILE_NAME
        )
        assert (
            ledger.claims["baseline_vs_current_process"]["sha256"]
            == (report["digests"]["registration"])
        )
        sealed = ledger.confirmation["attachments"]
        assert set(sealed) == {"baseline_report.json"}
        log = (pathlib.Path(result.directory) / "custody_log.jsonl").read_text()
        assert log.count('"event":"open"') + log.count('"event": "open"') == 1

    def test_the_current_decision_is_never_a_model_feature(self, tmp_path):
        result = self.run(self.frame(), tmp_path, self.charter_file(tmp_path))

        profile = self.read(result, "dataset_profile.json")
        plan = profile["plan"]
        assert "current" not in plan["numeric"] + plan["categorical"]

    def test_costs_from_data_cap_the_claim_at_unverified(self, tmp_path):
        kinds = (costs.Basis.DATA,) * 4
        result = self.run(
            self.frame(), tmp_path, self.charter_file(tmp_path, kinds)
        )

        report = self.read(result, "baseline_report.json")
        assert report["claim"]["tier"] == "unverified"
        why = self.read(result, "framing_provenance.json")
        assert why["tier_ceiling"] == "unverified"
        assert why["cost_entries_not_from_a_person"]

    def test_selective_labels_on_x_stop_the_comparison(self, tmp_path):
        result = self.run(
            self.frame(selective=True),
            tmp_path,
            self.charter_file(tmp_path),
            unlabeled="ignore",
        )

        report = self.read(result, "baseline_report.json")
        assert report["status"] == "not_issued"
        assert report["selective_labels"]["flagged"] is True
        assert report["claim"]["tier"] == "unverified"

    def test_the_column_needs_a_cost_model(self, tmp_path):
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(effect=0.5, quota=3), signing_key=KEY
        )
        with pytest.raises(errors.ConfigError, match="cost_model"):
            self.run(self.frame(), tmp_path, path)

    def test_a_charter_run_without_the_column_is_unchanged(self, tmp_path):
        result = support.make_project(
            self.frame(),
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=self.charter_file(tmp_path),
            group="entity",
        ).run()

        folder = pathlib.Path(result.directory)
        assert not (folder / "baseline_report.json").exists()
        assert "registered_claims" not in self.read(
            result, "confirmed_claims.json"
        )

    @pytest.mark.usefixtures("certified")
    def test_claims_lists_and_verifies_the_registered_claim(
        self, tmp_path, capsys
    ):
        result = self.run(self.frame(), tmp_path, self.charter_file(tmp_path))

        rows = claims_audit.Audit(result.directory).inventory()
        registered = [r for r in rows if r.get("kind") == "baseline"]
        assert len(registered) == 1
        assert registered[0]["status"] in {"issued", "not_shown"}
        verified = claims_audit.Audit(result.directory).verify()
        names = {f.name: f.status for f in verified.findings}
        assert (
            names["registered claims: files hash to the sealed ledger"]
            == "pass"
        )
        assert verified.ok
        assert cli.Registry.main(["claims", "list", str(result.directory)]) == 0
        assert "registered baseline" in capsys.readouterr().out

        folder = pathlib.Path(result.directory)
        report = json.loads((folder / "baseline_report.json").read_text())
        report["issued"] = not report["issued"]
        (folder / "baseline_report.json").write_text(json.dumps(report))
        assert not claims_audit.Audit(result.directory).verify().ok

    @staticmethod
    def kinds(result):
        lines = (pathlib.Path(result.directory) / "events.jsonl").read_text()
        return [json.loads(line)["kind"] for line in lines.splitlines()]

    @pytest.mark.usefixtures("certified")
    def test_the_selected_model_is_the_subject_of_the_claim(self, tmp_path):
        result = self.run(
            self.frame(),
            tmp_path,
            self.charter_file(tmp_path),
            subject="selected_model",
        )

        report = self.read(result, "baseline_report.json")
        assert report["status"] in {"issued", "not_shown"}
        assert len(report["endpoints"]) == 2
        subject = report["rule"]
        assert subject["kind"] == "selected_model"
        assert subject["model"] == result.model
        assert report["reference_rule"]["kind"] == "standardised_logistic"
        order = self.kinds(result)
        assert order.index("selection.frozen") < order.index("ledger.completed")
        assert order.index("ledger.completed") < order.index("test.opened")
        claims = self.read(result, "confirmed_claims.json")
        entry = claims["registered_claims"]["baseline_vs_current_process"]
        assert entry["sha256"] == report["digests"]["registration"]
        assert subject["selection_sha256"]
        log = (pathlib.Path(result.directory) / "custody_log.jsonl").read_text()
        assert log.count('"event":"open"') + log.count('"event": "open"') == 1

    def test_the_default_subject_is_still_the_frozen_rule(self, tmp_path):
        result = self.run(self.frame(), tmp_path, self.charter_file(tmp_path))

        report = self.read(result, "baseline_report.json")
        assert report["rule"]["kind"] == "standardised_logistic"
        order = self.kinds(result)
        assert order.index("ledger.completed") < order.index("selection.frozen")
