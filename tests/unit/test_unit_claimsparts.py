"""The checks of a claims audit, module by module.

The ledger is stood in for by a plain namespace with the attributes each
check reads (`head`, `sealed`, `header`, `confirmation`, `remaining`, `claims`,
`control`), so each branch is driven directly.
"""

import json
import types

import pytest

from scmle.artifacts.claims_audit import attestation
from scmle.artifacts.claims_audit import custody
from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import registration
from scmle.artifacts.claims_audit import seal
from scmle.artifacts.claims_audit import verdict
from scmle.assurance import coverage_run
from scmle.assurance.ledger import confirm
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing
from scmle.decision import reports


class UnitClaimsparts:
    """Fixtures and helpers the unit claimsparts tests share."""

    @staticmethod
    def ledger(**fields):
        defaults = {
            "head": "abcdef0123456789",
            "sealed": "abcdef0123456789",
            "header": {"rule": {"rule": "holm"}, "charter_hash": "c"},
            "confirmation": None,
            "remaining": None,
            "claims": {},
            "control": None,
        }
        return types.SimpleNamespace(**{**defaults, **fields})


class TestAnchor:
    """The claims file is checked against the confirmation row's hash."""

    def test_a_refusal_after_the_confirmation_does_not_fail_it(self):
        """A refused second opening moves the head, not the sealed hash."""
        moved = UnitClaimsparts.ledger(head="f" * 64, sealed="abcdef0123456789")
        found = seal.Seal(
            ".",
            document={"heads": {"ledger": "abcdef0123456789"}},
            ledger=moved,
        ).anchor()
        assert found.status == verdict.PASS
        assert seal.Seal(
            ".", document={"heads": {"ledger": "f" * 64}}, ledger=moved
        ).anchor().status == (verdict.FAIL)

    def test_an_unsealed_ledger_fails(self):
        """Without a confirmation row nothing can be named."""
        found = seal.Seal(
            ".",
            document={"heads": {"ledger": None}},
            ledger=UnitClaimsparts.ledger(sealed=None),
        ).anchor()
        assert found.status == verdict.FAIL


class TestUnitClaimsparts:
    """The unit claimsparts tests."""

    @staticmethod
    def write(path, body):
        path.write_text(json.dumps(body), encoding="utf-8")
        return path

    def test_the_file_names_of_a_charter_run(self):
        assert files.CHARTER_FILE == "analysis_charter.json"
        assert files.CUSTODY_FILE == "custody_log.jsonl"
        assert files.CONTROL_FILE == "negative_control.json"
        assert files.BASELINE_FILE == "baseline_report.json"
        assert files.CAUSAL_FILE == "causal_claims.json"

    def test_read_optional_returns_only_json_objects(self, tmp_path):
        assert (
            files.Claims((tmp_path / "none.json").parent).read(
                (tmp_path / "none.json").name
            )
            is None
        )
        assert (
            files.Claims((self.write(tmp_path / "a.json", [1])).parent).read(
                (self.write(tmp_path / "a.json", [1])).name
            )
            is None
        )
        assert files.Claims(
            (self.write(tmp_path / "b.json", {"k": 1})).parent
        ).read((self.write(tmp_path / "b.json", {"k": 1})).name) == {"k": 1}
        (tmp_path / "c.json").write_text("{", encoding="utf-8")
        assert (
            files.Claims((tmp_path / "c.json").parent).read(
                (tmp_path / "c.json").name
            )
            is None
        )

    def test_admit_stamps_a_row_and_refuses_another_version(self):
        row = files.Claims.admit(
            qualification.Claim, {"identifier": "h1", "tier": "x"}
        )
        assert row["identifier"] == "h1"
        assert row["schema_version"] == qualification.Claim.current
        with pytest.raises(errors.InputError, match="schema version 1"):
            files.Claims.admit(qualification.Check, {"schema_version": 1})

    def test_recall_refuses_a_missing_or_foreign_claims_file(self, tmp_path):
        with pytest.raises(errors.ArtifactError, match="cannot read"):
            files.Claims(tmp_path).recall()
        self.write(tmp_path / confirm.CLAIMS_FILE, {"other": 1})
        with pytest.raises(errors.ArtifactError, match="not a claims document"):
            files.Claims(tmp_path).recall()
        self.write(tmp_path / confirm.CLAIMS_FILE, [1])
        with pytest.raises(errors.ArtifactError, match="not a claims document"):
            files.Claims(tmp_path).recall()

    def test_rehydrate_turns_a_ledger_error_into_an_artifact_error(
        self, tmp_path
    ):
        with pytest.raises(errors.ArtifactError):
            files.Claims(tmp_path).rehydrate()

    def test_openings_fail_a_second_open_and_an_unopened_confirmation(self):
        name = "n"
        twice = custody.Custody(".", document={"outcome": "x"}).openings(
            name, 2
        )
        assert twice == verdict.Finding(
            name=name, status=verdict.FAIL, detail="C was opened 2 times"
        )
        confirmed = {"outcome": confirm.CONFIRMED}
        assert custody.Custody(".", document=confirmed).openings(
            name, 0
        ) == verdict.Finding(
            name=name,
            status=verdict.FAIL,
            detail="outcome is confirmed but C has no open event",
        )
        assert (
            custody.Custody(".", document=confirmed).openings(name, 1) is None
        )
        assert custody.Custody(
            ".", document={"outcome": "no_survivors"}
        ).openings(name, 0) == (
            verdict.Finding(
                name=name,
                status=verdict.PASS,
                detail="C not opened (outcome no_survivors)",
            )
        )
        assert (
            custody.Custody(".", document={"outcome": "no_survivors"}).openings(
                name, 1
            )
            is None
        )

    @staticmethod
    def frozen(detail):
        return [
            {"event": "selection_frozen", "detail": detail},
            {"event": "open"},
        ]

    def test_the_frozen_selection_must_come_once_before_the_open(self):
        document = {"digests": {"survivors": "s"}}
        entries = self.frozen({"survivors_sha256": "s"})
        names = [e["event"] for e in entries]
        assert (
            custody.Custody(".", document=document).collate(entries, names)
            is None
        )
        reversed_entries = entries[::-1]
        assert custody.Custody(".", document=document).collate(
            reversed_entries, [e["event"] for e in reversed_entries]
        ) == ("no single selection_frozen before the open")
        doubled = [entries[0], *entries]
        assert custody.Custody(".", document=document).collate(
            doubled, [e["event"] for e in doubled]
        ) == ("no single selection_frozen before the open")

    def test_the_frozen_hashes_must_match_the_claims(self):
        entries = self.frozen({"survivors_sha256": "s", "family_sha256": "f"})
        names = ["selection_frozen", "open"]
        assert custody.Custody(
            ".", document={"digests": {"survivors": "t"}}
        ).collate(entries, names) == (
            "frozen survivor hash differs from the claims"
        )
        document = {
            "digests": {"survivors": "s"},
            "second": {"family_sha256": "g"},
        }
        assert custody.Custody(".", document=document).collate(
            entries, names
        ) == ("frozen family hash differs from the claims")
        document["second"]["family_sha256"] = "f"
        assert (
            custody.Custody(".", document=document).collate(entries, names)
            is None
        )

    def test_custody_is_skipped_without_a_log_and_fails_on_a_broken_chain(
        self,
        tmp_path,
    ):
        found = custody.Custody(tmp_path, document={}, key=None).custodial()
        assert found.status == verdict.SKIPPED
        assert found.detail == "custody_log.jsonl is not in the run"
        self.write(tmp_path / files.CUSTODY_FILE, {"event": "open", "set": "C"})
        assert (
            custody.Custody(tmp_path, document={}, key=None).custodial().status
            == verdict.FAIL
        )
        assert (
            custody.Custody(tmp_path, key=None).audit().status == verdict.FAIL
        )
        self.write(tmp_path / coverage_run.CLAIM_FILE, {"k": 1})
        assert (
            custody.Coverage(tmp_path, key=None).corroborate().status
            == verdict.FAIL
        )

    def test_a_custody_log_that_is_not_json_fails_the_check(self, tmp_path):
        (tmp_path / files.CUSTODY_FILE).write_text(
            "not json\n", encoding="utf-8"
        )
        found = custody.Custody(tmp_path, document={}, key=None).custodial()
        assert found.status == verdict.FAIL
        assert found.detail.startswith(
            f"{files.CUSTODY_FILE} is not JSON lines"
        )
        (tmp_path / files.CUSTODY_FILE).write_bytes(b"\xff\n")
        assert (
            custody.Custody(tmp_path, document={}, key=None).custodial().status
            == verdict.FAIL
        )

    def test_tampered_names_each_unregistered_missing_or_changed_file(
        self, tmp_path
    ):
        first, second, third, fourth = reports.DECISION_FILES
        self.write(tmp_path / first, {"a": 1})
        self.write(tmp_path / second, {"b": 1})
        (tmp_path / fourth).write_text("[1]", encoding="utf-8")
        registered = {
            second: signing.Signer.digest({"b": 2}),
            third: signing.Signer.digest({"c": 1}),
        }
        assert custody.Custody(tmp_path).tampered(registered) == [
            f"{first}: not registered",
            f"{second}: differs from the registered hash",
            f"{third}: missing",
            f"{fourth}: unreadable ({fourth} is not a JSON object)",
        ]
        assert custody.Custody(tmp_path / "none").tampered({}) == []

    def test_decision_files_without_a_registration(self, tmp_path):
        assert custody.Custody(tmp_path, key=None).audit() is None
        self.write(tmp_path / reports.DECISION_FILES[0], {"a": 1})
        found = custody.Custody(tmp_path, key=None).audit()
        assert found == verdict.Finding(
            name="decision files: hashes match the custody log",
            status=verdict.SKIPPED,
            detail="the run registered no decision file hashes (older run)",
        )

    def test_coverage_report_problems(self, tmp_path):
        path = tmp_path / coverage_run.REPORT_FILE
        assert custody.Coverage(path.parent).examine("h") == []
        self.write(path, {"claim_sha256": "h"})
        assert custody.Coverage(path.parent).examine("h") == []
        assert custody.Coverage(path.parent).examine(None) == []
        assert custody.Coverage(path.parent).examine("g") == [
            "coverage_report.json: names another claim"
        ]
        path.write_text("{", encoding="utf-8")
        assert (
            custody.Coverage(path.parent)
            .examine("h")[0]
            .startswith("coverage_report.json: unreadable (")
        )

    def test_corroborate_without_claim_or_log(self, tmp_path):
        assert custody.Coverage(tmp_path, key=None).corroborate() is None
        self.write(tmp_path / coverage_run.CLAIM_FILE, {"k": 1})
        found = custody.Coverage(tmp_path, key=None).corroborate()
        assert found.status == verdict.SKIPPED
        assert found.detail == "custody_log.jsonl is not in the run"

    def test_orphaned_judges_registration_against_evaluation(self):
        name = "n"
        unevaluated = {"status": confirm.NOT_EVALUATED}
        assert registration.Registration.orphaned(
            name, unevaluated, {"x": 1}
        ).status == (verdict.FAIL)
        assert registration.Registration.orphaned(
            name, unevaluated, None
        ) == verdict.Finding(
            name=name,
            status=verdict.SKIPPED,
            detail="the claim could not be tested on C",
        )
        assert registration.Registration.orphaned(
            name, {"status": "met"}, None
        ) == (
            verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the claim is not registered in the ledger",
            )
        )
        assert (
            registration.Registration.orphaned(
                name, {"status": "met"}, {"x": 1}
            )
            is None
        )

    def test_reconcile_compares_the_status_with_the_test_and_the_seal(self):
        sealed = UnitClaimsparts.ledger(
            confirmation={"claims": {"coverage_nominal": {"status": "met"}}}
        )
        assert (
            registration.Registration(".", ledger=sealed).reconcile(
                {"status": "met"}, {"status": "met"}
            )
            == []
        )
        assert registration.Registration(
            ".", ledger=UnitClaimsparts.ledger()
        ).reconcile({"status": "met"}, {"status": "missed"}) == [
            "the status does not follow from the test",
            "the status differs from the sealed ledger row",
        ]

    def test_reconfirm_is_absent_without_a_document(self, tmp_path):
        assert (
            registration.Registration(
                tmp_path, ledger=UnitClaimsparts.ledger()
            ).reconfirm()
            is None
        )

    def test_witness_compares_the_control_file_with_the_ledger(self, tmp_path):
        name = "negative control matches the ledger"
        assert (
            registration.Registration(tmp_path, ledger=UnitClaimsparts.ledger())
            .witness()
            .status
            == verdict.SKIPPED
        )
        body = {"control": 1}
        self.write(tmp_path / files.CONTROL_FILE, body)
        assert (
            registration.Registration(tmp_path, ledger=UnitClaimsparts.ledger())
            .witness()
            .status
            == verdict.SKIPPED
        )
        matching = UnitClaimsparts.ledger(
            control={"sha256": signing.Signer.digest(body)}
        )
        assert registration.Registration(
            tmp_path, ledger=matching
        ).witness() == verdict.Finding(
            name=name, status=verdict.PASS, detail="hash equal"
        )
        other = UnitClaimsparts.ledger(control={"sha256": "0"})
        assert (
            registration.Registration(tmp_path, ledger=other).witness().status
            == verdict.FAIL
        )
        (tmp_path / files.CONTROL_FILE).write_text("{", encoding="utf-8")
        assert registration.Registration(
            tmp_path, ledger=matching
        ).witness() == verdict.Finding(
            name=name,
            status=verdict.FAIL,
            detail="negative_control.json is not JSON",
        )

    def test_check_registered_lists_every_disagreement(self, tmp_path):
        attached = {"a": 1}
        self.write(tmp_path / "attached.json", attached)
        sealed = UnitClaimsparts.ledger(
            claims={"h1": {"sha256": "x", "kind": "plain"}},
            confirmation={
                "claims": {"h1": {"sha256": "x"}},
                "attachments": {
                    "attached.json": signing.Signer.digest(attached)
                },
            },
        )
        document = {
            "registered_claims": {"h1": {"sha256": "x"}},
            "attachments": {"attached.json": signing.Signer.digest(attached)},
        }
        assert registration.Registration(
            tmp_path, document=document, ledger=sealed
        ).check() == (
            verdict.Finding(
                name="registered claims: files hash to the sealed ledger",
                status=verdict.PASS,
                detail="1 claim(s), 1 file(s) bound",
            )
        )
        self.write(tmp_path / "attached.json", {"a": 2})
        found = registration.Registration(
            tmp_path, document={"registered_claims": {}}, ledger=sealed
        ).check()
        assert found.detail == (
            "claims file and confirmation row differ; "
            "attached.json: differs from the sealed hash; "
            "attachment hashes differ from the claims file"
        )
        (tmp_path / "attached.json").unlink()
        sealed.claims["h2"] = {"sha256": "y", "kind": "plain"}
        found = registration.Registration(
            tmp_path, document=document, ledger=sealed
        ).check()
        assert found.detail == (
            "h2: registration hash differs; attached.json: missing"
        )

    def test_misnamed_checks_the_baseline_registration(self, tmp_path):
        assert (
            registration.Registration(
                tmp_path, ledger=UnitClaimsparts.ledger()
            ).misnamed()
            == []
        )
        self.write(
            tmp_path / files.BASELINE_FILE,
            {"digests": {"registration": "r"}, "schema_version": 2},
        )
        claims = {
            "b1": {"kind": "baseline", "sha256": "r"},
            "b2": {"kind": "baseline", "sha256": "s"},
            "p1": {"kind": "plain", "sha256": "t"},
        }
        assert registration.Registration(
            tmp_path, ledger=UnitClaimsparts.ledger(claims=claims)
        ).misnamed() == ["b2: report names another registration"]

    def test_the_ledger_head_must_be_named(self):
        found = seal.Seal(
            ".",
            document={"heads": {"ledger": "abcdef0123456789"}},
            ledger=UnitClaimsparts.ledger(),
        ).anchor()
        assert found == verdict.Finding(
            name="claims file names the ledger head",
            status=verdict.PASS,
            detail="head abcdef012345",
        )
        assert (
            seal.Seal(".", document={}, ledger=UnitClaimsparts.ledger())
            .anchor()
            .status
            == verdict.FAIL
        )

    def test_authenticate_is_skipped_without_a_charter(self, tmp_path):
        found = seal.Charter(
            tmp_path, ledger=UnitClaimsparts.ledger(), key=None
        ).authenticate()
        assert found == [
            verdict.Finding(
                name="charter verifies and matches the ledger",
                status=verdict.SKIPPED,
                detail="analysis_charter.json is not in the run",
            )
        ]

    def test_ruled_compares_the_rules_used_with_the_charter(self):
        rules = types.SimpleNamespace(ledger="holm", confirmation="hochberg")
        assert (
            seal.Charter(".", ledger=UnitClaimsparts.ledger())
            .ruled(None)
            .status
            == verdict.SKIPPED
        )
        assert seal.Charter(".", ledger=UnitClaimsparts.ledger()).ruled(
            rules
        ) == verdict.Finding(
            name="chartered rules were used",
            status=verdict.PASS,
            detail="holm and hochberg",
        )
        used = UnitClaimsparts.ledger(confirmation={"rule": "hochberg"})
        assert (
            seal.Charter(".", ledger=used).ruled(rules).status == verdict.PASS
        )
        other = UnitClaimsparts.ledger(confirmation={"rule": "bonferroni"})
        assert seal.Charter(".", ledger=other).ruled(rules).detail == (
            "ledger rule 'holm' / confirmation rule 'bonferroni' differ from "
            "the charter's 'holm' / 'hochberg'"
        )
        ledgered = UnitClaimsparts.ledger(header={"rule": {"rule": "bh"}})
        assert (
            seal.Charter(".", ledger=ledgered).ruled(rules).status
            == verdict.FAIL
        )

    @staticmethod
    def survivors(*ids):
        return types.SimpleNamespace(sha256="s", hypotheses=ids)

    def test_compare_names_each_differing_header_field(self):
        sealed = {
            "outcome": "confirmed",
            "rule": "holm",
            "alpha_confirm": "1/20",
        }
        document = {
            "digests": {"survivors": "s"},
            "outcome": "confirmed",
            "rule": "holm",
            "alpha": "1/20",
        }
        assert (
            seal.Seal(".", document=document).compare(sealed, self.survivors())
            == []
        )
        assert seal.Seal(".", document={}).compare(
            sealed, self.survivors()
        ) == [
            "survivor hash",
            "outcome",
            "rule",
            "alpha_confirm",
        ]

    def test_crosscheck_needs_a_sealed_ledger(self):
        found = seal.Seal(
            ".", document={}, ledger=UnitClaimsparts.ledger()
        ).crosscheck()
        assert found == verdict.Finding(
            name="claims agree with the sealed ledger",
            status=verdict.FAIL,
            detail="the ledger is not sealed",
        )

    def test_crosscheck_agrees_on_ids_and_the_confirmed_set(self):
        sealed = UnitClaimsparts.ledger(
            confirmation={
                "outcome": "confirmed",
                "rule": "holm",
                "alpha_confirm": "1/20",
                "confirmed": ["h1"],
            },
            remaining=self.survivors("h1", "h2"),
        )
        document = {
            "digests": {"survivors": "s"},
            "outcome": "confirmed",
            "rule": "holm",
            "alpha": "1/20",
            "claims": [
                {"identifier": "h1", "tier": "confirmed"},
                {"identifier": "h2", "tier": "suggestive"},
            ],
        }
        assert seal.Seal(
            ".", document=document, ledger=sealed
        ).crosscheck() == verdict.Finding(
            name="claims agree with the sealed ledger",
            status=verdict.PASS,
            detail="1 confirmed of 2 claims",
        )
        document["claims"] = document["claims"][:1]
        document["second"] = {"x": 1}
        assert seal.Seal(
            ".", document=document, ledger=sealed
        ).crosscheck().detail == (
            "differs from the ledger: claim ids differ from the frozen "
            "survivors, second-stage accounting"
        )
        sealed.confirmation["confirmed"] = []
        sealed.confirmation["outcome"] = confirm.NO_SURVIVORS
        empty = {**document, "outcome": confirm.NO_SURVIVORS, "claims": []}
        empty.pop("second")
        assert (
            seal.Seal(".", document=empty, ledger=sealed).crosscheck().status
            == verdict.PASS
        )

    def test_upheld_is_true_only_for_confirmed(self):
        assert seal.Seal.upheld({"tier": "confirmed"}) is True
        assert seal.Seal.upheld({"tier": "suggestive"}) is False
        assert seal.Seal.upheld({}) is False

    def test_rederive_replays_the_adjustment(self):
        assert seal.Seal(
            ".", document={"outcome": "no_survivors"}
        ).rederive() == verdict.Finding(
            name="confirmation replays from the p-values on C",
            status=verdict.SKIPPED,
            detail="outcome is 'no_survivors'",
        )
        document = {
            "outcome": confirm.CONFIRMED,
            "rule": "bonferroni",
            "alpha": "1/20",
            "checks": [
                {"identifier": "h1:C", "p_value": 0.01},
                {"identifier": "h2:C", "p_value": 0.2},
            ],
            "claims": [
                {
                    "identifier": "h1",
                    "adjusted_p_value": 0.02,
                    "tier": "confirmed",
                },
                {
                    "identifier": "h2",
                    "adjusted_p_value": 0.4,
                    "tier": "suggestive",
                },
            ],
        }
        assert seal.Seal(".", document=document).rederive() == verdict.Finding(
            name="confirmation replays from the p-values on C",
            status=verdict.PASS,
            detail="2 hypotheses, rule bonferroni",
        )
        document["claims"][1]["adjusted_p_value"] = 0.41
        assert (
            seal.Seal(".", document=document).rederive().detail
            == "h2: adjusted p differs"
        )
        document["claims"][1]["adjusted_p_value"] = 0.4
        document["claims"][1]["tier"] = "confirmed"
        assert (
            seal.Seal(".", document=document).rederive().detail
            == "h2: tier differs"
        )
        document["claims"][0]["adjusted_p_value"] = None
        assert (
            seal.Seal(".", document=document).rederive().detail
            == "h1: adjusted p differs"
        )
        assert (
            seal.Seal(".", document={"outcome": confirm.CONFIRMED})
            .rederive()
            .detail.startswith("cannot replay: KeyError")
        )

    def test_stage_two_record_problems_names_each_inconsistency(self):
        frozen_set = self.survivors("h1", "h2")
        record = {
            "family": ["h2"],
            "family_sha256": "e",
            "survivors_sha256": "s",
        }
        assert seal.Seal.screen(record, frozen_set, {"h1"}, ["h2"], "e") == []
        wrong = {"family": [], "family_sha256": "x", "survivors_sha256": "y"}
        assert seal.Seal.screen(wrong, frozen_set, {"h9"}, ["h2"], "e") == [
            "a withdrawn id is not a survivor",
            "family is not survivors minus withdrawn",
            "family hash",
            "survivor hash",
        ]

    def test_tally_checks_the_withdrawal_accounting(self):
        name = "second-stage accounting is consistent"
        assert seal.Seal(
            ".", document={}, ledger=UnitClaimsparts.ledger()
        ).tally() == verdict.Finding(
            name=name, status=verdict.SKIPPED, detail="no withdrawal rule ran"
        )
        assert seal.Seal(
            ".", document={"second": {}}, ledger=UnitClaimsparts.ledger()
        ).tally().detail == ("the ledger has no frozen survivors")
        frozen_set = self.survivors("h1", "h2")
        family = ["h2"]
        record = {
            "withdrawn": ["h1"],
            "family": family,
            "family_sha256": signing.Signer.digest(
                {"survivors_sha256": "s", "family": family}
            ),
            "survivors_sha256": "s",
        }
        document = {
            "second": record,
            "checks": [{"identifier": "h2:C"}],
            "claims": [{"identifier": "h1", "tier": "suggestive"}],
        }
        sealed = UnitClaimsparts.ledger(remaining=frozen_set)
        assert seal.Seal(
            ".", document=document, ledger=sealed
        ).tally() == verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail="1 tested, 1 withdrawn before C opened",
        )
        document["checks"].append({"identifier": "h1:C"})
        document["checks"].append({"identifier": "h3:C"})
        document["claims"][0]["tier"] = "confirmed"
        assert seal.Seal(
            ".", document=document, ledger=sealed
        ).tally().detail == (
            "a withdrawn survivor was tested on C; "
            "a check on C is outside the family; "
            "a withdrawn survivor is confirmed"
        )

    def test_vouch_is_skipped_without_claims_or_charter(self, tmp_path):
        found = attestation.Attestation(tmp_path, key=None).vouch()
        assert found == verdict.Finding(
            name="causal attestations verify",
            status=verdict.SKIPPED,
            detail="no causal claims or charter file",
        )
        self.write(tmp_path / files.CAUSAL_FILE, {"tier": "unverified"})
        assert (
            attestation.Attestation(tmp_path, key=None).vouch().status
            == verdict.SKIPPED
        )
        self.write(tmp_path / files.CHARTER_FILE, {"charter": {"broken": True}})
        assert (
            attestation.Attestation(tmp_path, key=None).vouch().status
            == verdict.FAIL
        )

    def test_vet_reports_malformed_attestations(self):
        accepted, problems, unchecked = attestation.Attestation(
            ".", key=None
        ).vet({"accepted": [{"nonsense": 1}]}, None, {})
        assert accepted == {}
        assert len(problems) == 1
        assert problems[0].startswith("malformed attestation: ")
        assert unchecked is False
        assert attestation.Attestation(".", key=None).vet({}, None, {}) == (
            {},
            [],
            False,
        )
