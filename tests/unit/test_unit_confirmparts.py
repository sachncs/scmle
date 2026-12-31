"""Unit tests of the confirmation submodules, each by its full name."""

from fractions import Fraction
import json

import numpy
import pandas
import pytest

from scmle.assurance.custody import sealed
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.confirm import evaluation
from scmle.assurance.ledger.confirm import opening
from scmle.assurance.ledger.confirm import records
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing
from scmle.data.splitting.splitters import lockbox

ALPHA = Fraction(1, 20)


class TestUnitConfirmparts:
    """The unit confirmparts tests."""

    @staticmethod
    def world(rows, seed, effect=0.8):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"n0": rng.normal(size=rows), "n1": rng.normal(size=rows)}
            | {"s1": rng.normal(size=rows), "s2": rng.normal(size=rows)}
        )
        target = effect * (features["s1"] + features["s2"]) + rng.normal(
            size=rows
        )
        return features, pandas.Series(target, name="y")

    @staticmethod
    def explored(effect=0.8, control=True, exceeds=True):
        x, y = TestUnitConfirmparts.world(400, 1, effect)
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=Fraction(1, 10)
            ),
            alpha=ALPHA,
            seed=3,
        )
        explore.Plan.hypothesize(x, explore.NUMERIC).explore(ledger, x, y)
        if control:
            observed = 6 if exceeds else 0
            summary = controls.Control.summarize(
                "permuted_target", "strata", observed, (0,) * 20
            )
            ledger.negatives(summary.encode())
        return ledger

    @staticmethod
    def locker(features, target):
        log = sealed.Journal()
        locked = lockbox.Resident(features, target, tuple(range(len(target))))
        return sealed.Locker("C", locked, log)

    @staticmethod
    def commitment(claim_id="baseline"):
        return records.Commitment(
            identifier=claim_id,
            kind="baseline",
            statement="beats the rule",
            sha256="a" * 64,
        )

    @staticmethod
    def docket(claim_id="baseline", doc="baseline.json", fail=False):
        def run(features, target):
            if fail:
                raise RuntimeError("runner broke")
            return records.Output(
                statuses={claim_id: "pass"},
                documents={doc: {"rows": len(target)}},
            )

        return records.Docket(
            registered=(TestUnitConfirmparts.commitment(claim_id),), run=run
        )

    # ---- records ---------------------------------------------------------------

    def test_the_outcome_codes_have_their_values(self):
        assert records.POLICIES == ("unconfirmed", "thresholdout")
        assert records.ACTOR == "confirmation"
        assert records.CLAIMS_FILE == "confirmed_claims.json"
        assert (records.CONFIRMED, records.NO_SURVIVORS) == (
            "confirmed",
            "no_survivors",
        )
        assert records.FLOOR_NOT_EXCEEDED == "floor_not_exceeded"
        assert records.NO_CONFIRMATION_SET == "no_confirmation_set"
        assert records.PIPELINE_FAILURE == "pipeline_failure"
        assert records.NO_CONTROL == "no_negative_control"
        assert records.ALL_WITHDRAWN == "all_withdrawn"
        assert (records.NOT_EVALUATED, records.FAILED) == (
            "not_evaluated",
            "failed",
        )

    def test_a_withdrawal_with_reasons_must_be_accounted(self):
        with pytest.raises(errors.InputError, match="must be accounted"):
            records.Withdrawal(reasons={"h": "why"}, rule={}, accounted=False)
        assert (
            records.Withdrawal(reasons={}, rule={}, accounted=False).accounted
            is False
        )

    def test_merge_returns_none_or_the_single_runner(self):
        assert records.Docket.merge() is None
        assert records.Docket.merge(None, None) is None
        one = self.docket()
        assert records.Docket.merge(None, one) is one

    def test_merge_refuses_repeated_claim_ids(self):
        with pytest.raises(errors.InputError, match="claim ids must be unique"):
            records.Docket.merge(
                self.docket("a"), self.docket("a", "other.json")
            )

    def test_merged_runners_share_one_frame_and_isolate_a_crash(self):
        merged = records.Docket.merge(
            self.docket("a", "a.json"),
            self.docket("b", fail=True),
            self.docket("c", "c.json"),
        )
        assert [c.identifier for c in merged.registered] == ["a", "b", "c"]
        out = merged.run(pandas.DataFrame(), pandas.Series([1, 2]))
        assert out.statuses == {"a": "pass", "b": "failed", "c": "pass"}
        assert out.documents == {"a.json": {"rows": 2}, "c.json": {"rows": 2}}

    def test_merged_runners_refuse_a_shared_document_name(self):
        merged = records.Docket.merge(
            self.docket("a", "x.json"), self.docket("b", "x.json")
        )
        with pytest.raises(
            errors.InputError, match=r"two claims wrote \['x.json'\]"
        ):
            merged.run(pandas.DataFrame(), pandas.Series([1]))

    @staticmethod
    def make_claim(identifier, tier):
        return qualification.Claim(
            identifier=identifier,
            statement="s",
            checks=(f"{identifier}:X",),
            adjusted_p_value=None,
            effect=0.1,
            tier=tier,
            assumptions=("a",),
        )

    def test_a_confirmation_lists_confirmed_claims_and_serializes(
        self, tmp_path
    ):
        result = records.Confirmation(
            outcome="confirmed",
            reason="r",
            claims=(
                self.make_claim("h1", qualification.Tier.UNVERIFIED),
                qualification.Claim(
                    identifier="h2",
                    statement="s",
                    checks=("h2:X", "h2:C"),
                    adjusted_p_value=0.01,
                    effect=0.2,
                    tier=qualification.Tier.CONFIRMED,
                    assumptions=("a",),
                ),
            ),
            checks=(),
            rule="by",
            confirm=Fraction(1, 20),
            survivors_sha256="s" * 64,
            ledger_head="l" * 64,
            head=None,
            control=None,
            documents={"d.json": {"x": 1}},
        )
        assert [c.identifier for c in result.confirmed] == ["h2"]
        record = result.encode()
        assert record["schema_version"] == 2
        assert record["alpha"] == "1/20"
        assert record["digests"] == {"survivors": "s" * 64}
        assert record["heads"] == {"ledger": "l" * 64, "custody": None}
        assert record["negative_control"] is None
        assert "second" not in record
        assert "registered_claims" not in record
        assert record["attachments"] == {
            "d.json": signing.Signer.digest({"x": 1})
        }
        assert record["note"].startswith("Only claims with tier 'confirmed'")
        path = tmp_path / "deep" / "c.json"
        result.write(path)
        assert json.loads(path.read_text()) == json.loads(json.dumps(record))

    # ---- evaluation ------------------------------------------------------------

    def test_assumptions_list_the_rule_and_a_withdrawal(self):
        lines = evaluation.Verification.assumptions(budget.Correction.BY, 3)
        assert len(lines) == 5
        assert lines[0].endswith(
            "(rule by, family of 3 survivors fixed before C was opened)"
        )
        more = evaluation.Verification.assumptions(
            budget.Correction.HOLM, 2, withdrawn=1
        )
        assert len(more) == 6
        assert more[1].startswith("1 survivor(s) were withdrawn")

    def test_default_encoding_codes_labels_in_text_order(self):
        assert evaluation.Verification.encode(
            pandas.Series([3, 1])
        ).tolist() == [
            3.0,
            1.0,
        ]
        codes = evaluation.Verification.encode(
            pandas.Series(["b", None, "a", "b"])
        )
        assert codes[[0, 2, 3]].tolist() == [1.0, 0.0, 1.0]
        assert numpy.isnan(codes[1])

    def test_disclaim_and_verify_need_frozen_survivors(self):
        ledger = self.explored()
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="freeze"
        ):
            evaluation.Family(ledger=ledger).disclaim("x")
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="freeze"
        ):
            evaluation.Verification(ledger=ledger).verify(
                self.world(10, 0),
                budget.Correction.BY,
                ALPHA,
                evaluation.Verification.encode,
            )

    def test_disclaim_gives_one_unverified_claim_per_survivor(self):
        ledger = self.explored()
        survivors = ledger.freeze().hypotheses
        claims = evaluation.Family(ledger=ledger).disclaim("because")
        assert [c.identifier for c in claims] == list(survivors)
        assert {c.tier for c in claims} == {qualification.Tier.UNVERIFIED}
        assert claims[0].assumptions[0] == "not confirmed on C: because"
        spec = ledger.hypotheses[survivors[0]].spec
        assert (
            claims[0].statement
            == f"{spec.name}: evidence against '{spec.null}'"
        )
        assert evaluation.Family.statement(spec) == claims[0].statement

    def test_block_applies_the_gates_in_order(self):
        assert (
            evaluation.Family(ledger=self.explored()).block(require=True)
            is None
        )
        missing = evaluation.Family(ledger=self.explored(control=False)).block(
            require=True
        )
        assert missing[0] == records.NO_CONTROL
        assert (
            evaluation.Family(ledger=self.explored(control=False)).block(
                require=False
            )
            is None
        )
        floor = evaluation.Family(ledger=self.explored(exceeds=False)).block(
            require=True
        )
        assert floor[0] == records.FLOOR_NOT_EXCEEDED
        assert floor[1].endswith("; no claim is promoted")
        empty = evaluation.Family(ledger=self.explored(effect=0.0)).block(
            require=True
        )
        if empty is not None and empty[0] == records.NO_SURVIVORS:
            assert empty[2] == ()

    def test_stage_two_record_accounts_the_remaining_family(self):
        ledger = self.explored()
        survivors = ledger.freeze().hypotheses
        first = survivors[0]
        record = evaluation.Family(ledger=ledger).account(
            records.Withdrawal(
                reasons={first: "unstable"}, rule={"name": "stability"}
            )
        )
        assert record["withdrawn"] == {first: "unstable"}
        assert record["family"] == list(survivors[1:])
        assert record["survivors"] == list(survivors)
        assert record["rule"] == {"name": "stability"}
        assert record["statement"] == records.STAGE_TWO_STATEMENT
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            match="not frozen survivors",
        ):
            evaluation.Family(ledger=ledger).account(
                records.Withdrawal(reasons={"zz": "x"}, rule={})
            )

    def test_verify_confirms_the_signal_on_fresh_rows(self):
        ledger = self.explored()
        survivors = ledger.freeze().hypotheses
        claims, checks = evaluation.Verification(ledger=ledger).verify(
            self.world(400, 2),
            budget.Correction.BY,
            ALPHA,
            evaluation.Verification.encode,
        )
        assert [c.identifier for c in claims] == list(survivors)
        assert len(checks) == len(survivors)
        confirmed = {
            ledger.hypotheses[c.identifier].spec.column
            for c in claims
            if c.tier is qualification.Tier.CONFIRMED
        }
        assert confirmed == {"s1", "s2"}
        for check in checks:
            assert check.subset is qualification.Subset.CONFIRMATION
            passed = check.tier is qualification.Tier.CONFIRMED
            assert check.decision is (
                qualification.Decision.WARN
                if passed
                else qualification.Decision.PASS
            )

    def test_verify_leaves_withdrawn_survivors_untested(self):
        ledger = self.explored()
        survivors = ledger.freeze().hypotheses
        record = evaluation.Family(ledger=ledger).account(
            records.Withdrawal(reasons={survivors[0]: "why"}, rule={})
        )
        claims, checks = evaluation.Verification(ledger=ledger).verify(
            self.world(400, 2),
            budget.Correction.BY,
            ALPHA,
            evaluation.Verification.encode,
            record,
        )
        assert [c.identifier for c in claims] == list(survivors)
        assert claims[0].tier is qualification.Tier.UNVERIFIED
        assert (
            claims[0].assumptions[0].startswith("withdrawn before C was opened")
        )
        assert len(checks) == len(survivors) - 1

    # ---- opening ---------------------------------------------------------------

    def test_enforce_accepts_both_policies_and_match_needs_the_session(self):
        records.Policy(name="unconfirmed").enforce()
        records.Policy(name="thresholdout").enforce()
        with pytest.raises(errors.ConfigError, match="needs a reuse session"):
            records.Policy(name="thresholdout").match(None)
        with pytest.raises(
            errors.ConfigError, match="failure policy must be one"
        ):
            records.Policy(name="lenient").enforce()
        with pytest.raises(
            errors.ConfigError, match="failure policy must be one"
        ):
            records.Policy(name="lenient").match(None)

    def test_phrase_and_tip_describe_a_crash_and_a_log(self):
        sentence = records.Policy().phrase("testing on C", ValueError("bad"))
        assert sentence == (
            "the confirmation failed while testing on C (ValueError: bad); C is "
            "spent and all claims stay unverified (failure policy: unconfirmed)"
        )
        assert opening.Custody(log=None).tip() is None
        assert (
            opening.Custody(
                log=type("L", (), {"entries": [{"hash": "h1"}, {"hash": 2}]})()
            ).tip()
            == "2"
        )

    def test_a_confirmation_without_a_runner_registers_nothing(self):
        result = opening.Opening.confirm(self.explored(), None, alpha=ALPHA)
        assert result.registered is None
        assert result.documents == {}

    def test_account_marks_unevaluated_claims(self):
        body = {}
        registered, documents = self.docket().account(body, None)
        assert registered == {
            "baseline": {
                "kind": "baseline",
                "sha256": "a" * 64,
                "status": "not_evaluated",
            }
        }
        assert documents == {}
        assert body["attachments"] == {}
        ran = records.Output(
            statuses={"baseline": "pass"}, documents={"b.json": {"k": 1}}
        )
        registered, documents = self.docket().account(body, ran)
        assert registered["baseline"]["status"] == "pass"
        assert body["attachments"] == {
            "b.json": signing.Signer.digest({"k": 1})
        }

    def test_confirm_without_c_records_no_confirmation_set(self):
        ledger = self.explored()
        result = opening.Opening.confirm(ledger, None, alpha=ALPHA)
        assert result.outcome == records.NO_CONFIRMATION_SET
        assert result.reason == "no confirmation set exists for this run"
        assert result.head is None
        assert result.checks == ()
        assert ledger.confirmation is not None
        with pytest.raises(errors.LeakageError, match="already used"):
            opening.Opening.confirm(ledger, None, alpha=ALPHA)

    def test_confirm_tests_once_and_denies_a_second_attempt(self):
        ledger = self.explored()
        source = self.locker(*self.world(400, 2))
        result = opening.Opening.confirm(ledger, source, alpha=ALPHA)
        assert result.outcome == records.CONFIRMED
        assert result.reason.endswith("survivors confirmed on C by by at 0.05")
        assert result.head == source.log.entries[-1]["hash"]
        events = [e["event"] for e in source.log.entries]
        assert "selection_frozen" in events
        with pytest.raises(errors.LeakageError):
            opening.Opening.confirm(ledger, source, alpha=ALPHA)
        assert source.log.entries[-1]["event"] == "denied"

    def test_a_blocked_family_still_opens_c_for_registered_claims(self):
        ledger = self.explored(control=False)
        source = self.locker(*self.world(50, 2))
        result = opening.Opening.confirm(
            ledger, source, alpha=ALPHA, docket=self.docket()
        )
        assert result.outcome == records.NO_CONTROL
        assert result.reason.endswith(
            "; C was opened for the registered claims only"
        )
        assert result.registered["baseline"]["status"] == "pass"
        assert result.documents == {"baseline.json": {"rows": 50}}

    def test_a_crashing_runner_marks_its_claims_failed(self):
        ledger = self.explored()
        source = self.locker(*self.world(400, 2))
        result = opening.Opening.confirm(
            ledger, source, alpha=ALPHA, docket=self.docket(fail=True)
        )
        assert result.outcome == records.CONFIRMED
        assert result.registered["baseline"]["status"] == "failed"
        assert "claims_failed" in [e["event"] for e in source.log.entries]

    def test_a_failing_encoder_gives_a_pipeline_failure(self):
        ledger = self.explored()

        def broken(target):
            raise ArithmeticError("nope")

        result = opening.Opening.confirm(
            ledger, self.locker(*self.world(400, 2)), alpha=ALPHA, encode=broken
        )
        assert result.outcome == records.PIPELINE_FAILURE
        assert "testing on C (ArithmeticError: nope)" in result.reason
        assert {c.tier for c in result.claims} == {
            qualification.Tier.UNVERIFIED
        }

    def test_withdrawing_every_survivor_keeps_c_shut(self):
        ledger = self.explored()
        survivors = ledger.freeze().hypotheses
        source = self.locker(*self.world(50, 2))
        result = opening.Opening.confirm(
            ledger,
            source,
            alpha=ALPHA,
            withdrawal=records.Withdrawal(
                reasons=dict.fromkeys(survivors, "why"), rule={}
            ),
        )
        assert result.outcome == records.ALL_WITHDRAWN
        assert not source.opened
        assert result.second["family"] == []

    def test_preregister_hashes_the_family_and_registered_claims(self):
        ledger = self.explored()
        survivors = ledger.freeze()
        log = sealed.Journal()
        plain = opening.Custody(log=log).preregister(
            ledger, survivors, budget.Correction.BY, None, ()
        )
        assert plain == survivors.sha256
        entry = log.entries[-1]
        assert entry["event"] == "selection_frozen"
        assert entry["detail"]["rule"] == "by"
        with_claims = opening.Custody(log=log).preregister(
            ledger, survivors, budget.Correction.BY, None, (self.commitment(),)
        )
        assert with_claims == signing.Signer.digest(
            {"family": survivors.sha256, "registered": [["baseline", "a" * 64]]}
        )
        assert log.entries[-1]["detail"]["registered_claims"] == ["baseline"]

    def test_finish_needs_frozen_survivors(self):
        ledger = self.explored()
        terms = records.Terms(
            rule=budget.Correction.BY,
            alpha=ALPHA,
            encode=evaluation.Verification.encode,
            record=None,
            runner=None,
        )
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="freeze"
        ):
            opening.Opening(ledger=ledger, terms=terms).finish(
                outcome="x", reason="r", claims=(), checks=(), head=None
            )
