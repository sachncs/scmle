"""A causal charter run: the identification stage and its files."""

import dataclasses
import json
import pathlib

import numpy
import pandas
import pytest
import support

from scmle import cli
from scmle.artifacts import claims_audit
import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.charter import sealing
import scmle.assurance.ledger.ledger
from scmle.causal.identification import attest
import scmle.causal.identification.run.documents
from scmle.contracts import errors
from scmle.contracts import signing
from tests.unit.test_charter_contracts import CharterContracts

KEY = "identification-key"
ASSUMPTIONS = (
    "unconfoundedness_given:x1,x2",
    "positivity",
    "no_interference",
)


ATTESTORS = (
    causal.Attestor(
        name="Dr. A. Rivera",
        role="study statistician",
        assumptions=ASSUMPTIONS[:2],
    ),
    causal.Attestor(
        name="J. Okafor", role="domain lead", assumptions=ASSUMPTIONS[2:]
    ),
)


class TestIdentificationStage:
    """The identification stage tests."""

    @staticmethod
    def causal_frame() -> pandas.DataFrame:
        rng = numpy.random.default_rng(0)
        rows = 600
        x1, x2 = rng.normal(size=rows), rng.normal(size=rows)
        t = (rng.uniform(size=rows) < 1 / (1 + numpy.exp(-0.5 * x1))).astype(
            int
        )
        y = 2.0 * t + x1 - 0.5 * x2 + rng.normal(size=rows)
        return pandas.DataFrame({"x1": x1, "x2": x2, "t": t, "y": y})

    @staticmethod
    def charter_file(
        tmp_path, assumptions, dag=None, subgroups=(), attestors=(), signed=None
    ) -> pathlib.Path:
        base = CharterContracts.make_charter(effect=0.5, quota=3)
        estimand = dataclasses.replace(
            base.estimand,
            kind="causal",
            causal=causal.Question(
                treatment="t",
                outcome="y",
                estimand="ATE",
                assumptions=assumptions,
                strategies=("backdoor_aipw",),
                dag=dag,
                subgroups=subgroups,
                attestors=attestors,
                attestations=None if signed is None else str(signed),
            ),
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(
                estimand=estimand, effect=0.5, quota=3
            ),
            KEY,
        )
        return path

    @staticmethod
    def run(
        tmp_path,
        assumptions,
        dag=None,
        subgroups=(),
        frame=None,
        attestors=(),
        signed=None,
    ):
        return support.make_project(
            TestIdentificationStage.causal_frame() if frame is None else frame,
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=TestIdentificationStage.charter_file(
                tmp_path, assumptions, dag, subgroups, attestors, signed
            ),
        ).run()

    @staticmethod
    def read(result, name):
        return json.loads((pathlib.Path(result.directory) / name).read_text())

    def test_an_identified_charter_estimates_on_the_single_opening_of_c(
        self, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:52.
        result = self.run(tmp_path, ASSUMPTIONS)
        plan = self.read(result, "identification_plan.json")
        report = self.read(result, "identification_report.json")
        claims = self.read(result, "causal_claims.json")
        assert plan["primary"] == "backdoor_aipw"
        estimate = report["estimate"]
        assert estimate["low"] < 2.0 < estimate["high"]
        assert abs(estimate["point"] - 2.0) < 0.6
        assert claims["status"] == "identified"
        assert claims["tier"] != "confirmed"
        assert "no named attestor" in " ".join(claims["reasons"])
        assert set(claims["hashes"]) == {
            "identification_plan.json",
            "identification_report.json",
            "falsification_report.json",
            "sensitivity_report.json",
        }
        folder = pathlib.Path(result.directory)
        log = (folder / "custody_log.jsonl").read_text()
        assert log.count('"event":"open"') + log.count('"event": "open"') == 1
        ledger = scmle.assurance.ledger.ledger.Ledger.load(
            folder / scmle.assurance.ledger.ledger.FILE_NAME
        )
        registered = ledger.claims["causal_primary_theta_zero"]
        assert registered["kind"] == "causal_primary"
        sealed = ledger.confirmation["attachments"]
        assert set(sealed) == set(
            scmle.causal.identification.run.documents.DOCUMENTS
        )
        for name, expected in sealed.items():
            assert signing.Signer.digest(self.read(result, name)) == expected
        assert ledger.confirmation["claims"] == {
            "causal_primary_theta_zero": {
                "kind": "causal_primary",
                "sha256": registered["sha256"],
                "status": "identified",
            }
        }

    def test_claims_prints_the_identification_status_and_verifies(
        self, tmp_path, capsys
    ):
        # Enforces docs/ARTIFACTS.md:52.
        result = self.run(tmp_path, ASSUMPTIONS)

        assert cli.Registry.main(["claims", "list", str(result.directory)]) == 0
        printed = capsys.readouterr().out
        assert "registered causal_primary" in printed
        assert "identification=identified" in printed
        verified = claims_audit.Audit(result.directory).verify()
        names = {f.name: f.status for f in verified.findings}
        assert (
            names["registered claims: files hash to the sealed ledger"]
            == "pass"
        )
        assert verified.ok

        folder = pathlib.Path(result.directory)
        report = json.loads((folder / "identification_report.json").read_text())
        report["estimate"]["point"] = 0.0
        (folder / "identification_report.json").write_text(json.dumps(report))
        assert not claims_audit.Audit(result.directory).verify().ok

    def test_a_declared_dag_is_loaded_checked_and_lifts_the_adjustment_cap(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:52.
        # Enforces website/src/pages/docs/artifacts.astro:30.
        # Enforces website/src/pages/docs/causal-decision.astro:57.
        graph = scmle.assurance.admissibility.dag.Dag(
            nodes=("t", "x1", "x2", "y"),
            edges=(("t", "y"), ("x1", "t"), ("x1", "y"), ("x2", "y")),
            latent=(),
            source="test",
            prompt="none",
        )
        path = tmp_path / "dag.json"
        path.write_text(json.dumps(graph.artifact()))
        result = self.run(tmp_path, ASSUMPTIONS, dag=str(path))

        report = self.read(result, "identification_report.json")
        assert report["dag"]["dag_hash"] == graph.digest()
        assert report["dag"]["falsification"]["ran"] is True
        assert report["dag"]["adjustment_members_refused"] == {}
        plan = self.read(result, "identification_plan.json")
        assert plan["primary"] == "backdoor_aipw"
        table = self.read(result, "admissibility_table.json")
        assert table["kind"] == "causal"
        assert table["digests"]["dag"] == graph.digest()
        claims = self.read(result, "causal_claims.json")
        assert "adjustment set is an unchecked attestation" not in " ".join(
            self.read(result, "identification_report.json")["notes"]
        )
        assert claims["status"] == "identified"

    def test_an_adjustment_member_that_is_a_descendant_makes_backdoor_ineligible(
        self,
        tmp_path,
    ):
        graph = scmle.assurance.admissibility.dag.Dag(
            nodes=("t", "x1", "x2", "y"),
            edges=(("t", "x2"), ("t", "y"), ("x1", "t"), ("x1", "y")),
            latent=(),
            source="test",
            prompt="none",
        )
        path = tmp_path / "dag.json"
        path.write_text(json.dumps(graph.artifact()))
        result = self.run(tmp_path, ASSUMPTIONS, dag=str(path))

        claims = self.read(result, "causal_claims.json")
        report = self.read(result, "identification_report.json")
        assert claims["status"] == "not_identified"
        assert "x2" in report["dag"]["adjustment_members_refused"]

    def test_a_dag_that_cannot_be_loaded_is_a_config_error(self, tmp_path):
        path = tmp_path / "dag.json"
        path.write_text("{}")
        with pytest.raises(errors.ConfigError, match="declared DAG"):
            self.run(tmp_path, ASSUMPTIONS, dag=str(path))

    def test_a_charter_no_strategy_identifies_is_refused_without_an_estimate(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:52.
        # Enforces website/src/pages/docs/artifacts.astro:30.
        # Enforces website/src/pages/docs/causal-decision.astro:40.
        # Enforces website/src/pages/docs/causal-decision.astro:55.
        result = self.run(tmp_path, ("positivity",))
        claims = self.read(result, "causal_claims.json")
        report = self.read(result, "identification_report.json")
        assert claims["status"] == "not_identified" and claims["tier"] is None
        assert report["estimate"] is None and report["action"] == "refuse_claim"
        assert result.evaluation["opened"] is True

    def test_subgroup_hypotheses_are_registered_and_reported_in_the_causal_files(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:52.
        frame = self.causal_frame()
        frame["seg"] = numpy.where(frame["x1"] > 0, "hi", "lo")
        plain = self.run(tmp_path / "plain", ASSUMPTIONS, frame=frame)
        split = self.run(
            tmp_path / "split",
            ASSUMPTIONS,
            subgroups=(causal.Subgroup(column="seg", values=("hi", "lo")),),
            frame=frame,
        )
        report = self.read(split, "identification_report.json")["subgroups"]
        assert report["rule"] == "holm" and report["family_size"] == 2
        assert {r["value"] for r in report["hypotheses"]} == {"hi", "lo"}
        assert report["rejected"] == ["seg=hi", "seg=lo"]
        claims = self.read(split, "causal_claims.json")
        assert claims["subgroups"]["family_size"] == 2
        assert "subgroups" not in self.read(plain, "causal_claims.json")
        registered = {}
        for name, result in (("plain", plain), ("split", split)):
            folder = pathlib.Path(result.directory)
            ledger = scmle.assurance.ledger.ledger.Ledger.load(
                folder / scmle.assurance.ledger.ledger.FILE_NAME
            )
            registered[name] = ledger.claims["causal_primary_theta_zero"][
                "sha256"
            ]
        assert registered["plain"] != registered["split"]
        assert claims_audit.Audit(split.directory).verify().ok

    @staticmethod
    def write_attestations(tmp_path, key=KEY, skip=()):
        """Signed statements bound to the hash of the charter on disk."""
        signed = tmp_path / "attestations.json"
        charter = TestIdentificationStage.charter_file(
            tmp_path, ASSUMPTIONS, attestors=ATTESTORS, signed=signed
        )
        scope = sealing.File(path=charter).read().digest
        items = []
        for number, assumption in enumerate(ASSUMPTIONS):
            if assumption in skip:
                continue
            item = attest.Attestation(
                assumption=assumption,
                attestor=ATTESTORS[0 if number < 2 else 1].name,
                statement="I judge this assumption to hold for the study population",
                evidence="design memo 2026-10",
                date="2020-01-01",
                expires="2099-01-01",
                scope=scope,
            ).signed(key)
            items.append(item.encode())
        signed.write_text(
            json.dumps({"format_version": 1, "attestations": items})
        )
        return signed

    @staticmethod
    def attested_run(tmp_path, monkeypatch, key=KEY, skip=()):
        monkeypatch.setenv("SCMLE_SIGNING_KEY", KEY)
        signed = TestIdentificationStage.write_attestations(tmp_path, key, skip)
        return TestIdentificationStage.run(
            tmp_path, ASSUMPTIONS, attestors=ATTESTORS, signed=signed
        )

    def test_verified_attestations_lift_the_claim_above_unverified(
        self, tmp_path, monkeypatch
    ):
        # Enforces docs/ARTIFACTS.md:52.
        result = self.attested_run(tmp_path, monkeypatch)
        claims = self.read(result, "causal_claims.json")
        assert claims["tier"] in ("attested", "confirmed")
        assert "no named attestor" not in " ".join(claims["reasons"])
        assert set(claims["assumptions"].values()) == {
            "Dr. A. Rivera",
            "J. Okafor",
        }
        assert len(claims["attestations"]["accepted"]) == 3
        verified = claims_audit.Audit(result.directory, key=KEY).verify()
        names = {f.name: f.status for f in verified.findings}
        assert names["causal attestations verify"] == "pass"
        assert verified.ok

    def test_a_forged_or_missing_attestation_leaves_the_claim_unverified(
        self, tmp_path, monkeypatch
    ):
        # Enforces docs/ARTIFACTS.md:52.
        # Enforces website/src/pages/docs/artifacts.astro:30.
        forged = self.attested_run(
            tmp_path / "forged", monkeypatch, key="forger"
        )
        claims = self.read(forged, "causal_claims.json")
        assert claims["tier"] == "unverified"
        assert "no named attestor" in " ".join(claims["reasons"])
        assert "signature does not verify" in " ".join(
            claims["attestations"]["rejected"].values()
        )
        missing = self.attested_run(
            tmp_path / "missing", monkeypatch, skip=(ASSUMPTIONS[2],)
        )
        claims = self.read(missing, "causal_claims.json")
        assert claims["tier"] == "unverified"
        assert list(claims["attestations"]["rejected"]) == [ASSUMPTIONS[2]]

    def test_verify_fails_when_the_attestations_do_not_check_out(
        self, tmp_path, monkeypatch
    ):
        result = self.attested_run(tmp_path, monkeypatch)
        wrong = claims_audit.Audit(result.directory, key="other-key").verify()
        status = {f.name: f.status for f in wrong.findings}
        assert status["causal attestations verify"] == "fail"
        monkeypatch.delenv("SCMLE_SIGNING_KEY")
        nokey = claims_audit.Audit(result.directory).verify()
        status = {f.name: f.status for f in nokey.findings}
        assert status["causal attestations verify"] == "skipped"

    def test_a_charter_without_attestors_stays_unverified_and_verifies(
        self, tmp_path
    ):
        result = self.run(tmp_path, ASSUMPTIONS)
        assert self.read(result, "causal_claims.json")["tier"] == "unverified"
        verified = claims_audit.Audit(result.directory).verify()
        names = {f.name: f.status for f in verified.findings}
        assert names["causal attestations verify"] == "pass"
