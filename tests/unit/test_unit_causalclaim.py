"""The causal estimate registered as a ledger claim."""

import json
import re

import pandas
import pytest

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.causal import claim
from scmle.causal.identification import attest
from scmle.causal.identification import select
from scmle.causal.identification.run import analysis
from scmle.contracts import errors
from scmle.contracts import signing
from tests.unit.test_identification_run import IdentificationRun

BUDGET = budget.Alpha.create(0.05, 0.1)
ASSUMPTIONS = ("unconfoundedness_given:a,b", "positivity", "no_interference")
KEY = "attestor-key"
SCOPE = "ab" * 32


class TestUnitCausalclaim:
    """The unit causalclaim tests."""

    @staticmethod
    def block(**changes):
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": ASSUMPTIONS,
            "strategies": ("backdoor_aipw",),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def graph():
        return scmle.assurance.admissibility.dag.Dag.build(
            source="test",
            edges=(("a", "t"), ("a", "y"), ("b", "t"), ("b", "y"), ("t", "y")),
        )

    def test_the_claim_names_are_fixed(self):
        assert claim.KIND == "causal_primary"
        assert claim.IDENTIFIER == "causal_primary_theta_zero"
        assert claim.FILE == "causal_claims.json"

    def test_an_unseal_of_no_path_is_none(self):
        assert scmle.assurance.admissibility.dag.Dag.unseal(None) is None
        assert scmle.assurance.admissibility.dag.Dag.unseal("") is None

    def test_an_unseal_loads_a_stored_graph(self, tmp_path):
        path = tmp_path / "dag.json"
        path.write_text(json.dumps(self.graph().artifact()), encoding="utf-8")
        loaded = scmle.assurance.admissibility.dag.Dag.unseal(str(path))
        assert loaded.digest() == self.graph().digest()

    def test_an_unseal_of_a_bad_file_is_a_config_error(self, tmp_path):
        missing = tmp_path / "missing.json"
        with pytest.raises(
            errors.ConfigError, match="cannot load the declared DAG"
        ):
            scmle.assurance.admissibility.dag.Dag.unseal(str(missing))
        broken = tmp_path / "broken.json"
        broken.write_text("{", encoding="utf-8")
        with pytest.raises(
            errors.ConfigError, match=re.escape(f"declared DAG {broken}: ")
        ):
            scmle.assurance.admissibility.dag.Dag.unseal(str(broken))
        tampered = tmp_path / "tampered.json"
        document = self.graph().artifact()
        document["hash"] = "0" * 64
        tampered.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(errors.ConfigError):
            scmle.assurance.admissibility.dag.Dag.unseal(str(tampered))

    def test_a_registration_hashes_the_frozen_claim(self):
        spec = self.block()
        plan = select.Plan.select(spec)
        found = claim.Claim(
            spec=spec, plan=plan, alpha=BUDGET, dag=self.graph()
        ).commitment(120)
        body = {
            "hypothesis": "ATE of t on y = 0",
            "causal": spec.encode(),
            "strategy": "backdoor_aipw",
            "dag": self.graph().digest(),
            "alpha_confirm": str(BUDGET.confirmation.alpha),
            "exploration_rows": 120,
        }
        assert found.identifier == "causal_primary_theta_zero"
        assert found.kind == "causal_primary"
        assert found.statement == (
            "ATE of t on y differs from zero, by backdoor_aipw, under the "
            "attested assumptions"
        )
        assert found.sha256 == signing.Signer.digest(body)
        unbound = claim.Claim(spec=spec, plan=plan, alpha=BUDGET)
        bare = unbound.commitment(120)
        assert bare.sha256 == signing.Signer.digest({**body, "dag": None})
        assert unbound.commitment(121).sha256 != (bare.sha256)

    def test_a_jsonable_document_is_its_json_round_trip(self):
        stamp = pandas.Timestamp("2026-01-01")
        assert claim.Runner.jsonable({"a": (1, 2), "b": stamp}) == {
            "a": [1, 2],
            "b": str(stamp),
        }

    def test_a_credit_without_an_attestations_file_is_a_config_error(self):
        spec = self.block()
        with pytest.raises(
            errors.ConfigError, match="declares no attestations file"
        ):
            claim.Claim(
                spec=spec, plan=select.Plan.select(spec), alpha=BUDGET
            ).credit(SCOPE, KEY)
        unplanned = self.block(assumptions=("positivity",))
        with pytest.raises(
            errors.ConfigError, match="declares no attestations file"
        ):
            claim.Claim(
                spec=unplanned, plan=select.Plan.select(unplanned), alpha=BUDGET
            ).credit(SCOPE, KEY)

    @staticmethod
    def attested(tmp_path, records):
        path = tmp_path / "attestations.json"
        path.write_text(
            json.dumps({"format_version": 1, "attestations": records}),
            encoding="utf-8",
        )
        return TestUnitCausalclaim.block(
            attestors=(
                causal.Attestor(
                    name="Ann", role="statistician", assumptions=ASSUMPTIONS
                ),
            ),
            attestations=str(path),
        )

    @staticmethod
    def signed(assumption):
        return (
            attest.Attestation(
                assumption=assumption,
                attestor="Ann",
                statement="holds",
                evidence="memo",
                date="2020-01-01",
                expires="2099-01-01",
                scope=SCOPE,
            )
            .signed(KEY)
            .encode()
        )

    def test_a_credit_accepts_the_valid_signed_attestations(self, tmp_path):
        spec = self.attested(tmp_path, [self.signed(a) for a in ASSUMPTIONS])
        primary = claim.Claim(
            spec=spec, plan=select.Plan.select(spec), alpha=BUDGET
        )
        applied = primary.credit(SCOPE, KEY)
        needed = select.STRATEGIES["backdoor_aipw"].prerequisites(spec)
        assert applied.accepted == dict.fromkeys(needed, "Ann")
        wrong = primary.credit(SCOPE, "other")
        assert wrong.accepted == {}

    def test_a_credit_of_a_malformed_file_is_a_config_error(self, tmp_path):
        spec = self.attested(tmp_path, [self.signed(ASSUMPTIONS[0])] * 2)
        with pytest.raises(errors.ConfigError, match="one attestation"):
            claim.Claim(
                spec=spec, plan=select.Plan.select(spec), alpha=BUDGET
            ).credit(SCOPE, KEY)

    def test_a_rig_of_an_unidentified_charter_is_none(self):
        spec = self.block(assumptions=("positivity",))
        assert claim.Claim.identified(spec, BUDGET) is None

    def test_a_rig_with_attestors_needs_the_charter_hash(self, tmp_path):
        spec = self.attested(tmp_path, [self.signed(a) for a in ASSUMPTIONS])
        with pytest.raises(
            errors.ConfigError, match="attestors need the charter hash"
        ):
            claim.Claim.identified(spec, BUDGET).docket(
                IdentificationRun.observational(100, 1), "y"
            )

    def test_a_rig_registers_and_runs_the_claim_on_the_released_rows(self):
        spec = self.block()
        x = IdentificationRun.observational(1200, 1)
        docket = claim.Claim.identified(spec, BUDGET).docket(
            x, "y", attestors={}
        )
        (registered,) = docket.registered
        assert registered == (
            claim.Claim(
                spec=spec, plan=select.Plan.select(spec), alpha=BUDGET
            ).commitment(1200)
        )
        c = IdentificationRun.observational(1200, 2)
        output = docket.run(c.drop(columns="y"), c["y"])
        expected = analysis.Identification(
            spec=spec, x=x, budget=BUDGET
        ).identify(c, attestors={})
        assert output.statuses == {
            "causal_primary_theta_zero": expected.documents[
                "causal_claims.json"
            ]["status"]
        }
        assert output.documents == {
            k: claim.Runner.jsonable(v) for k, v in expected.documents.items()
        }

    def test_a_rig_with_attestors_credits_the_signed_file(self, tmp_path):
        spec = self.attested(tmp_path, [self.signed(a) for a in ASSUMPTIONS])
        x = IdentificationRun.observational(1200, 1)
        docket = claim.Claim.identified(spec, BUDGET).docket(
            x, "y", scope=SCOPE, key=KEY
        )
        c = IdentificationRun.observational(1200, 2)
        output = docket.run(c.drop(columns="y"), c["y"])
        claims = output.documents["causal_claims.json"]
        assert claims["assumptions"]["positivity"] == "Ann"
        assert "attestations" in claims
