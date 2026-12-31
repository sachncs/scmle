"""Targeted tests for claims-audit behaviours the main suite left unpinned."""

import json
import shutil
import types

import pytest

from scmle.artifacts import claims_audit
from scmle.assurance import coverage_confirm
from scmle.assurance import coverage_run
from scmle.assurance.charter import sealing
from scmle.assurance.custody import sealed
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.data.splitting.splitters import lockbox
from scmle.decision import reports
from tests.unit.test_charter_causal import CharterCausal
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_claims_audit import ClaimsAudit
from tests.unit.test_claims_audit import FOUR
from tests.unit.test_claims_audit import KEY
from tests.unit.test_ledger_governed import LedgerGoverned

SHA = "a" * 64
CHAIN = "ledger chain verifies and decisions replay"
CUSTODY = "custody log: selection frozen before C opened, C opened once"
DECISION = "decision files: hashes match the custody log"
COVERAGE = "coverage claim: registered before the rows were read"
CHARTER = "charter verifies and matches the ledger"


class TestClaimsAuditMutants:
    """The claims audit mutants tests."""

    @pytest.fixture(scope="module")
    def template(self, tmp_path_factory):
        folder = tmp_path_factory.mktemp("template")
        ClaimsAudit.make_run(folder)
        return folder

    @pytest.fixture
    def run(self, template, tmp_path):
        target = tmp_path / "run"
        shutil.copytree(template, target)
        return target

    @staticmethod
    def finding(name, status, detail):
        return claims_audit.Finding(name=name, status=status, detail=detail)

    def test_verification_serializes_every_field(self):
        # Enforces docs/READING_RESULTS.md:365.
        # Enforces website/src/learn/reading-results.html:191-192.
        items = (
            self.finding("a", claims_audit.PASS, "x"),
            self.finding("b", claims_audit.SKIPPED, "y"),
            self.finding("c", claims_audit.FAIL, "z"),
        )
        result = claims_audit.Verification(directory="some/dir", findings=items)
        assert result.encode() == {
            "directory": "some/dir",
            "ok": False,
            "passed": 1,
            "findings": [
                {"name": "a", "status": "pass", "detail": "x"},
                {"name": "b", "status": "skipped", "detail": "y"},
                {"name": "c", "status": "fail", "detail": "z"},
            ],
        }
        assert (
            claims_audit.Verification(directory="d", findings=items[:2]).ok
            is True
        )

    def test_read_claims_refuses_unreadable_and_foreign_documents(
        self, tmp_path
    ):
        with pytest.raises(errors.ArtifactError, match=r"cannot read .*claims"):
            claims_audit.Audit(tmp_path).recall()
        path = tmp_path / confirm.CLAIMS_FILE
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(errors.ArtifactError, match=r"^cannot read "):
            claims_audit.Audit(tmp_path).recall()
        path.write_text(json.dumps({"other": 1}), encoding="utf-8")
        with pytest.raises(
            errors.ArtifactError, match=r"is not a claims document$"
        ):
            claims_audit.Audit(tmp_path).recall()
        path.write_text(json.dumps([{"claims": 1}]), encoding="utf-8")
        with pytest.raises(
            errors.ArtifactError, match=r"is not a claims document"
        ):
            claims_audit.Audit(tmp_path).recall()
        path.write_text(json.dumps({"claims": []}), encoding="utf-8")
        assert claims_audit.Audit(tmp_path).recall() == {
            "schema_version": 2,
            "claims": [],
        }

    def test_read_optional_returns_only_json_objects(self, tmp_path):
        path = tmp_path / "x.json"
        assert claims_audit.Audit(path.parent).read(path.name) is None
        path.write_text("[1]", encoding="utf-8")
        assert claims_audit.Audit(path.parent).read(path.name) is None
        path.write_text("{bad", encoding="utf-8")
        assert claims_audit.Audit(path.parent).read(path.name) is None
        path.write_text('{"a": 1}', encoding="utf-8")
        assert claims_audit.Audit(path.parent).read(path.name) == {"a": 1}

    def test_column_of_names_the_feature_or_none(self, run):
        ledger = claims_audit.Audit(run).rehydrate()
        claim_id = next(iter(ledger.hypotheses))
        assert claims_audit.Audit(".", ledger=ledger).locate(claim_id) == (
            ledger.hypotheses[claim_id].spec.column
        )
        assert (
            claims_audit.Audit(".", ledger=ledger).locate("h-unknown") is None
        )

    def test_list_and_show_work_when_the_claims_file_has_no_withdrawals(
        self, run
    ):
        ClaimsAudit.edit_claims(run, lambda d: d.pop("second"))
        rows = claims_audit.Audit(run).inventory()
        assert [r["withdrawn"] for r in rows] == [False, False]
        shown = claims_audit.Audit(run).inspect(rows[0]["claim_id"])
        assert shown["withdrawn"] is None

        def hollow(document):
            document["second"] = {}

        ClaimsAudit.edit_claims(run, hollow)
        assert [
            r["withdrawn"] for r in claims_audit.Audit(run).inventory()
        ] == [
            False,
            False,
        ]
        assert (
            claims_audit.Audit(run).inspect(rows[0]["claim_id"])["withdrawn"]
            is None
        )

    def test_show_claim_reports_every_recorded_part(self, run):
        document = json.loads((run / confirm.CLAIMS_FILE).read_text())
        ledger = claims_audit.Audit(run).rehydrate()
        checks_seen = set()
        for claim in document["claims"]:
            claim_id = claim["identifier"]
            shown = claims_audit.Audit(run).inspect(claim_id)
            result = ledger.results[claim_id]
            expected_check = (
                None if result.check is None else result.check.encode()
            )
            checks_seen.add(expected_check is None)
            assert shown["claim"] == claim
            assert (
                shown["hypothesis"] == ledger.hypotheses[claim_id].spec.encode()
            )
            assert shown["exploration"] == {
                "decision": result.decision,
                "level": str(result.level),
                "check": expected_check,
            }
            assert shown["outcome"] == document["outcome"]
            assert set(shown) == {
                "claim",
                "hypothesis",
                "exploration",
                "confirmation_check",
                "withdrawn",
                "outcome",
            }
        assert checks_seen

    def test_show_claim_names_the_known_claims_when_unknown(self, run):
        document = json.loads((run / confirm.CLAIMS_FILE).read_text())
        known = ", ".join(c["identifier"] for c in document["claims"])
        with pytest.raises(errors.ArtifactError) as caught:
            claims_audit.Audit(run).inspect("zz")
        assert str(caught.value) == f"no claim 'zz'; the run has: {known}"
        ClaimsAudit.edit_claims(run, lambda d: d.update(claims=[]))
        with pytest.raises(errors.ArtifactError) as empty:
            claims_audit.Audit(run).inspect("zz")
        assert str(empty.value) == "no claim 'zz'; the run has: none"

    def test_show_claim_needs_both_a_hypothesis_and_a_result(
        self, run, monkeypatch
    ):
        ClaimsAudit.edit_claims(
            run,
            lambda d: d.update(
                claims=[{"identifier": "h1", "tier": "confirmed"}], outcome="o"
            ),
        )
        thin = types.SimpleNamespace(
            claims={}, hypotheses={"h1": object()}, results={}
        )
        monkeypatch.setattr(claims_audit.Audit, "rehydrate", lambda self: thin)
        with pytest.raises(errors.ArtifactError) as caught:
            claims_audit.Audit(run).inspect("h1")
        assert str(caught.value) == "claim 'h1' is not in the sealed ledger"
        other = types.SimpleNamespace(
            claims={}, hypotheses={}, results={"h1": object()}
        )
        monkeypatch.setattr(claims_audit.Audit, "rehydrate", lambda self: other)
        with pytest.raises(
            errors.ArtifactError, match=r"not in the sealed ledger"
        ):
            claims_audit.Audit(run).inspect("h1")

    @staticmethod
    def registered_claim_run(folder, baseline_report=True, causal_report=True):
        features, target = LedgerGoverned.build(rows=500, seed=0, effect=0.7)
        cfeatures, ctarget = LedgerGoverned.build(rows=400, seed=9, effect=0.7)
        log = sealed.Journal(folder / claims_audit.CUSTODY_FILE, KEY)
        source = sealed.Locker(
            "C",
            lockbox.Resident(cfeatures, ctarget, tuple(range(len(ctarget)))),
            log,
        )
        charter = CharterContracts.make_charter()
        sealing.File(path=folder / claims_audit.CHARTER_FILE).inscribe(
            charter, signing_key=KEY
        )

        documents = {}
        if baseline_report:
            documents[claims_audit.BASELINE_FILE] = {
                "claim": {"tier": "attested"},
                "status": "identified",
                "digests": {"registration": SHA},
            }
        if causal_report:
            documents[claims_audit.CAUSAL_FILE] = {
                "tier": "confirmed",
                "status": "estimated",
            }

        def produce(frame, outcome):
            return confirm.Output(
                statuses={"base": "done", "cause": "held"}, documents=documents
            )

        runner = confirm.Docket(
            registered=(
                confirm.Commitment(
                    identifier="base",
                    kind="baseline",
                    statement="a baseline",
                    sha256=SHA,
                ),
                confirm.Commitment(
                    identifier="cause",
                    kind="causal_primary",
                    statement="a cause",
                    sha256="b" * 64,
                ),
            ),
            run=produce,
        )
        result = governed.Governance.govern(
            charter=charter,
            features=features,
            target=target,
            classification=False,
            source=source,
            run_dir=folder,
            docket=runner,
        )
        for name, body in documents.items():
            (folder / name).write_text(json.dumps(body), encoding="utf-8")
        return result

    def test_registered_claims_are_listed_with_report_tier_and_status(
        self, tmp_path
    ):
        self.registered_claim_run(tmp_path)
        rows = claims_audit.Audit(tmp_path).inventory()
        by_id = {r["claim_id"]: r for r in rows}
        assert by_id["base"] == {
            "claim_id": "base",
            "feature": None,
            "kind": "baseline",
            "tier": "attested",
            "status": "done",
            "identification": "identified",
            "adjusted_p_value": None,
            "effect": None,
            "withdrawn": False,
        }
        assert by_id["cause"] == {
            "claim_id": "cause",
            "feature": None,
            "kind": "causal_primary",
            "tier": "confirmed",
            "status": "held",
            "identification": "estimated",
            "adjusted_p_value": None,
            "effect": None,
            "withdrawn": False,
        }
        assert [r["claim_id"] for r in rows[-2:]] == ["base", "cause"]
        shown = claims_audit.Audit(tmp_path).inspect("base")
        assert shown["registered"]["kind"] == "baseline"
        assert shown["status"]["status"] == "done"
        assert shown["outcome"] == "confirmed"
        assert claims_audit.Audit(tmp_path, key=KEY).verify().ok

    def test_registered_claims_without_reports_fall_back_to_unverified(
        self, tmp_path
    ):
        self.registered_claim_run(
            tmp_path, baseline_report=False, causal_report=False
        )
        ledger = claims_audit.Audit(tmp_path).rehydrate()
        for row in claims_audit.Audit(tmp_path, ledger=ledger).enrolled():
            assert row["tier"] == "unverified"
            assert row["identification"] is None
            assert row["status"] in ("done", "held")
        stripped = types.SimpleNamespace(
            claims={"x": {"kind": "baseline"}}, confirmation=None
        )
        only = claims_audit.Audit(tmp_path, ledger=stripped).enrolled()
        assert only[0]["status"] == "not_stated"
        assert only[0]["tier"] == "unverified"
        empty = types.SimpleNamespace(
            claims={"x": {"kind": "other"}}, confirmation={}
        )
        assert claims_audit.Audit(tmp_path, ledger=empty).enrolled()[0][
            "status"
        ] == ("not_stated")
        thin = types.SimpleNamespace(
            claims={"x": {"kind": "other"}},
            confirmation={"claims": {"x": {"status": "ok"}}},
        )
        assert (
            claims_audit.Audit(tmp_path, ledger=thin).enrolled()[0]["status"]
            == "ok"
        )
        (tmp_path / claims_audit.BASELINE_FILE).write_text(
            "[1]", encoding="utf-8"
        )
        assert claims_audit.Audit(tmp_path, ledger=stripped).enrolled()[0][
            "tier"
        ] == ("unverified")

    def test_ledger_head_findings_are_exact(self, run):
        ledger = claims_audit.Audit(run).rehydrate()
        document = claims_audit.Audit(run).recall()
        assert claims_audit.Audit(
            ".", document=document, ledger=ledger
        ).anchor() == self.finding(
            "claims file names the ledger head",
            "pass",
            f"head {ledger.sealed[:12]}",
        )
        document["heads"]["ledger"] = "0" * 64
        assert claims_audit.Audit(
            ".", document=document, ledger=ledger
        ).anchor() == self.finding(
            "claims file names the ledger head",
            "fail",
            "confirmed_claims.json names a different ledger head",
        )

    @staticmethod
    def charter_namespace(rules, signed=True):
        return types.SimpleNamespace(
            digest="h" * 40,
            signed=signed,
            charter=types.SimpleNamespace(rules=rules),
        )

    def test_charter_findings_describe_the_signature_state(self, run):
        ledger = claims_audit.Audit(run).rehydrate()
        signed = claims_audit.Audit(run, ledger=ledger, key=KEY).authenticate()
        assert signed[0].name == CHARTER
        assert signed[0].detail.endswith("(signature verified)")
        assert signed[0].detail[:12] == ledger.header["charter_hash"][:12]
        assert signed[0].detail[12:13] == " "
        unsigned = claims_audit.Audit(
            run, ledger=ledger, key=None
        ).authenticate()
        assert unsigned[0].detail.endswith("(hash only, not signed)")
        assert unsigned[1] == self.finding(
            "chartered rules were used", "skipped", "the charter fixes no rules"
        )
        failed = claims_audit.Audit(
            run, ledger=ledger, key="another-key"
        ).authenticate()
        assert len(failed) == 1
        assert failed[0].name == CHARTER
        assert failed[0].status == "fail"
        assert failed[0].detail != "None"
        with pytest.raises(errors.ScmleError) as caught:
            sealing.File(path=run / claims_audit.CHARTER_FILE).read(
                signing_key="another-key"
            )
        assert failed[0].detail == str(caught.value)

    def test_chartered_rules_compare_both_ledger_and_confirmation_rules(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / claims_audit.CHARTER_FILE).write_text(
            "{}", encoding="utf-8"
        )
        rules = types.SimpleNamespace(ledger="lord++", confirmation="bh")
        monkeypatch.setattr(
            sealing.File,
            "read",
            lambda self, signing_key=None: (
                TestClaimsAuditMutants.charter_namespace(rules)
            ),
        )

        def ledger_with(used, confirmed):
            return types.SimpleNamespace(
                header={"charter_hash": "h" * 40, "rule": {"rule": used}},
                confirmation=confirmed,
            )

        step = "chartered rules were used"
        same = claims_audit.Audit(
            tmp_path, ledger=ledger_with("lord++", {"rule": "bh"}), key=None
        ).authenticate()
        assert same[1] == self.finding(step, "pass", "lord++ and bh")
        assert claims_audit.Audit(
            tmp_path, ledger=ledger_with("lord++", None), key=None
        ).authenticate()[1] == self.finding(step, "pass", "lord++ and bh")
        assert (
            claims_audit.Audit(
                tmp_path, ledger=ledger_with("lord++", {"other": 1}), key=None
            )
            .authenticate()[1]
            .status
            == "pass"
        )
        wrong_confirm = claims_audit.Audit(
            tmp_path, ledger=ledger_with("lord++", {"rule": "holm"}), key=None
        ).authenticate()
        assert wrong_confirm[1] == self.finding(
            step,
            "fail",
            "ledger rule 'lord++' / confirmation rule 'holm' differ from the "
            "charter's 'lord++' / 'bh'",
        )
        wrong_ledger = claims_audit.Audit(
            tmp_path, ledger=ledger_with("bh", {"rule": "bh"}), key=None
        ).authenticate()
        assert wrong_ledger[1].status == "fail"
        assert wrong_ledger[1].detail.startswith("ledger rule 'bh' / ")
        other_hash = types.SimpleNamespace(
            header={"charter_hash": "z", "rule": {"rule": "x"}},
            confirmation=None,
        )
        assert claims_audit.Audit(
            tmp_path, ledger=other_hash, key=None
        ).authenticate() == [
            self.finding(
                CHARTER, "fail", "the ledger names another charter hash"
            )
        ]

    def test_header_mismatches_are_named_in_a_fixed_order(self):
        survivors = types.SimpleNamespace(sha256="s", hypotheses=("h1",))
        row = {"outcome": "o", "rule": "r", "alpha_confirm": "a"}
        document = {
            "digests": {"survivors": "s"},
            "outcome": "o",
            "rule": "r",
            "alpha": "a",
        }
        assert (
            claims_audit.Audit(".", document=document).compare(row, survivors)
            == []
        )
        assert claims_audit.Audit(
            ".", document={"digests": {"survivors": "x"}}
        ).compare({}, survivors) == ["survivor hash"]
        assert claims_audit.Audit(
            ".",
            document={
                "digests": {"survivors": "x"},
                "outcome": "p",
                "rule": "q",
            },
        ).compare(row, survivors) == [
            "survivor hash",
            "outcome",
            "rule",
            "alpha_confirm",
        ]

    @staticmethod
    def make_sealed_ledger(confirmed=None, outcome="confirmed", stage_two=None):
        row = {
            "outcome": outcome,
            "rule": "holm",
            "alpha_confirm": "1/20",
            "stage_two": stage_two,
        }
        if confirmed is not None:
            row["confirmed"] = confirmed
        survivors = types.SimpleNamespace(sha256="s", hypotheses=("h1", "h2"))
        return types.SimpleNamespace(confirmation=row, remaining=survivors)

    @staticmethod
    def make_claims_document(**changes):
        document = {
            "digests": {"survivors": "s"},
            "outcome": "confirmed",
            "rule": "holm",
            "alpha": "1/20",
            "second": None,
            "claims": [
                {"identifier": "h1", "tier": "confirmed"},
                {"identifier": "h2", "tier": "unverified"},
            ],
        }
        document.update(changes)
        return document

    def test_claims_against_ledger_findings_are_exact(self):
        name = "claims agree with the sealed ledger"
        ledger = self.make_sealed_ledger(confirmed=["h1"])
        assert claims_audit.Audit(
            ".", document=self.make_claims_document(), ledger=ledger
        ).crosscheck() == self.finding(name, "pass", "1 confirmed of 2 claims")
        unsealed = types.SimpleNamespace(confirmation=None, remaining=None)
        assert claims_audit.Audit(
            ".", document=self.make_claims_document(), ledger=unsealed
        ).crosscheck() == self.finding(name, "fail", "the ledger is not sealed")
        half = types.SimpleNamespace(confirmation={}, remaining=None)
        assert (
            claims_audit.Audit(
                ".", document=self.make_claims_document(), ledger=half
            )
            .crosscheck()
            .status
            == "fail"
        )
        wrong_set = self.make_claims_document(
            claims=[
                {"identifier": "h1", "tier": "unverified"},
                {"identifier": "h2", "tier": "unverified"},
            ],
            second={"x": 1},
        )
        assert claims_audit.Audit(
            ".", document=wrong_set, ledger=ledger
        ).crosscheck() == self.finding(
            name,
            "fail",
            "differs from the ledger: confirmed set, second-stage accounting",
        )
        odd_ids = self.make_claims_document(claims=[{"identifier": "h9"}])
        assert claims_audit.Audit(
            ".", document=odd_ids, ledger=self.make_sealed_ledger(confirmed=[])
        ).crosscheck().detail == (
            "differs from the ledger: claim ids differ from the frozen survivors"
        )

    def test_claims_against_ledger_when_there_were_no_survivors(self):
        name = "claims agree with the sealed ledger"
        none = confirm.NO_SURVIVORS
        ledger = self.make_sealed_ledger(outcome=none)
        document = self.make_claims_document(outcome=none, claims=[])
        assert claims_audit.Audit(
            ".", document=document, ledger=ledger
        ).crosscheck() == self.finding(name, "pass", "0 confirmed of 0 claims")
        listed = self.make_claims_document(
            outcome=none, claims=[{"identifier": "h1", "tier": "unverified"}]
        )
        assert claims_audit.Audit(
            ".", document=listed, ledger=ledger
        ).crosscheck().detail == (
            "differs from the ledger: claim ids differ from the frozen survivors"
        )

    @staticmethod
    def replay_document(adjusted, p_value=1e-6, tier="confirmed"):
        return {
            "outcome": confirm.CONFIRMED,
            "rule": "holm",
            "alpha": "1/20",
            "claims": [
                {"identifier": "h1", "tier": tier, "adjusted_p_value": adjusted}
            ],
            "checks": [{"identifier": "h1:C", "p_value": p_value}],
        }

    def test_replay_tolerates_tiny_absolute_differences_only(self):
        name = "confirmation replays from the p-values on C"
        assert claims_audit.Audit(
            ".", document=self.replay_document(1e-6 + 5e-13)
        ).rederive() == self.finding(name, "pass", "1 hypotheses, rule holm")
        assert claims_audit.Audit(
            ".", document=self.replay_document(1e-6 + 5e-6)
        ).rederive() == self.finding(name, "fail", "h1: adjusted p differs")
        assert claims_audit.Audit(
            ".", document=self.replay_document(None)
        ).rederive() == self.finding(name, "fail", "h1: adjusted p differs")
        assert claims_audit.Audit(
            ".", document=self.replay_document(1e-6, tier="unverified")
        ).rederive() == self.finding(name, "fail", "h1: tier differs")
        broken = self.replay_document(1e-6)
        del broken["checks"]
        assert claims_audit.Audit(
            ".", document=broken
        ).rederive() == self.finding(
            name, "fail", "cannot replay: KeyError('checks')"
        )
        skipped = claims_audit.Audit(
            ".", document={"outcome": "none"}
        ).rederive()
        assert skipped.status == "skipped"
        assert skipped.name == name
        assert skipped.detail == "outcome is 'none'"

    def test_stage_two_record_problems_are_named_in_order(self):
        survivors = types.SimpleNamespace(sha256="s", hypotheses=("h1", "h2"))
        good = {"family": [], "family_sha256": "d", "survivors_sha256": "s"}
        assert (
            claims_audit.Audit.screen(good, survivors, {"h1", "h2"}, [], "d")
            == []
        )
        bad = {"family": ["h1"], "family_sha256": "x", "survivors_sha256": "y"}
        assert claims_audit.Audit.screen(
            bad, survivors, {"h1", "h9"}, [], "d"
        ) == [
            "a withdrawn id is not a survivor",
            "family is not survivors minus withdrawn",
            "family hash",
            "survivor hash",
        ]

    @staticmethod
    def stage_two_ledger():
        survivors = types.SimpleNamespace(
            sha256="s", hypotheses=("h1", "h2", "h3")
        )
        return types.SimpleNamespace(remaining=survivors)

    @staticmethod
    def stage_two_document(**changes):
        family = ["h1", "h2"]
        digest = signing.Signer.digest(
            {"survivors_sha256": "s", "family": family}
        )
        document = {
            "second": {
                "withdrawn": {"h3": "why"},
                "family": family,
                "family_sha256": digest,
                "survivors_sha256": "s",
            },
            "checks": [{"identifier": "h1:C"}, {"identifier": "h2:C"}],
            "claims": [
                {"identifier": "h1", "tier": "confirmed"},
                {"identifier": "h3", "tier": "unverified"},
            ],
        }
        document.update(changes)
        return document

    def test_stage_two_findings_are_exact(self):
        name = "second-stage accounting is consistent"
        ledger = self.stage_two_ledger()
        assert claims_audit.Audit(
            ".", document=self.stage_two_document(), ledger=ledger
        ).tally() == (
            self.finding(name, "pass", "2 tested, 1 withdrawn before C opened")
        )
        assert claims_audit.Audit(
            ".", document={}, ledger=ledger
        ).tally() == self.finding(name, "skipped", "no withdrawal rule ran")
        unfrozen = types.SimpleNamespace(remaining=None)
        assert claims_audit.Audit(
            ".", document=self.stage_two_document(), ledger=unfrozen
        ).tally() == (
            self.finding(name, "fail", "the ledger has no frozen survivors")
        )
        tested = self.stage_two_document(
            checks=[{"identifier": "h1:C"}, {"identifier": "h3:C"}]
        )
        assert claims_audit.Audit(
            ".", document=tested, ledger=ledger
        ).tally().detail == (
            "a withdrawn survivor was tested on C; "
            "a check on C is outside the family"
        )
        outside = self.stage_two_document(checks=[{"identifier": "h7:C"}])
        assert claims_audit.Audit(
            ".", document=outside, ledger=ledger
        ).tally().detail == ("a check on C is outside the family")
        confirmed = self.stage_two_document(
            claims=[{"identifier": "h3", "tier": "confirmed"}]
        )
        assert claims_audit.Audit(
            ".", document=confirmed, ledger=ledger
        ).tally() == self.finding(
            name, "fail", "a withdrawn survivor is confirmed"
        )
        bad_hash = self.stage_two_document()
        bad_hash["second"]["family_sha256"] = "x"
        assert claims_audit.Audit(
            ".", document=bad_hash, ledger=ledger
        ).tally().detail == ("family hash")

    def test_custody_open_finding_judges_how_often_c_was_opened(self):
        name = "n"
        confirmed = {"outcome": confirm.CONFIRMED}
        other = {"outcome": "none"}
        assert claims_audit.Audit(".", document=confirmed).openings(
            name, 2
        ) == self.finding(name, "fail", "C was opened 2 times")
        assert claims_audit.Audit(".", document=other).openings(
            name, 2
        ) == self.finding(name, "fail", "C was opened 2 times")
        assert claims_audit.Audit(".", document=confirmed).openings(
            name, 0
        ) == self.finding(
            name, "fail", "outcome is confirmed but C has no open event"
        )
        assert claims_audit.Audit(".", document=other).openings(
            name, 0
        ) == self.finding(name, "pass", "C not opened (outcome none)")
        assert (
            claims_audit.Audit(".", document=confirmed).openings(name, 1)
            is None
        )
        assert claims_audit.Audit(".", document=other).openings(name, 1) is None

    def test_frozen_selection_problems_are_named(self):
        frozen = {
            "event": "selection_frozen",
            "detail": {"survivors_sha256": "s"},
        }
        opened = {"event": "open"}
        document = {"digests": {"survivors": "s"}}
        names = ["selection_frozen", "open"]
        assert (
            claims_audit.Audit(".", document=document).collate(
                [frozen, opened], names
            )
            is None
        )
        missing = "no single selection_frozen before the open"
        assert (
            claims_audit.Audit(".", document=document).collate(
                [opened], ["open"]
            )
            == missing
        )
        assert (
            claims_audit.Audit(".", document=document).collate(
                [frozen, frozen, opened],
                ["selection_frozen", "selection_frozen", "open"],
            )
            == missing
        )
        assert (
            claims_audit.Audit(".", document=document).collate(
                [opened, frozen], ["open", "selection_frozen"]
            )
            == missing
        )
        assert (
            claims_audit.Audit(
                ".", document={"digests": {"survivors": "other"}}
            ).collate([frozen, opened], names)
            == "frozen survivor hash differs from the claims"
        )
        bare = {"event": "selection_frozen"}
        assert (
            claims_audit.Audit(".", document={}).collate([bare, opened], names)
            is None
        )
        with_family = dict(document, second={"family_sha256": "f"})
        assert (
            claims_audit.Audit(".", document=with_family).collate(
                [frozen, opened], names
            )
            == "frozen family hash differs from the claims"
        )
        matching = {
            "event": "selection_frozen",
            "detail": {"survivors_sha256": "s", "family_sha256": "f"},
        }
        assert (
            claims_audit.Audit(".", document=with_family).collate(
                [matching, opened], names
            )
            is None
        )

    @staticmethod
    def write_custody(folder, events, key=KEY):
        log = sealed.Journal(folder / claims_audit.CUSTODY_FILE, key)
        for set_id, event, detail in events:
            log.append(set_id, event, "tester", detail)
        return log

    def test_custody_findings_are_exact_for_hand_made_logs(self, tmp_path):
        # Enforces docs/CLI.md:180.
        # Enforces website/src/pages/docs/cli.astro:131.
        document = {"outcome": confirm.CONFIRMED, "digests": {"survivors": "s"}}
        assert claims_audit.Audit(
            tmp_path, document=document, key=KEY
        ).custodial() == self.finding(
            CUSTODY, "skipped", "custody_log.jsonl is not in the run"
        )
        self.write_custody(tmp_path, [("C", "sealed", {})])
        assert claims_audit.Audit(
            tmp_path, document=document, key=KEY
        ).custodial() == self.finding(
            CUSTODY, "fail", "outcome is confirmed but C has no open event"
        )
        other = {"outcome": "none", "digests": {"survivors": "s"}}
        assert claims_audit.Audit(
            tmp_path, document=other, key=KEY
        ).custodial() == self.finding(
            CUSTODY, "pass", "C not opened (outcome none)"
        )
        self.write_custody(
            tmp_path,
            [
                ("C", "open", {}),
                ("C", "selection_frozen", {"survivors_sha256": "s"}),
            ],
        )
        assert claims_audit.Audit(
            tmp_path, document=document, key=KEY
        ).custodial() == self.finding(
            CUSTODY, "fail", "no single selection_frozen before the open"
        )

    def test_custody_pass_counts_entries_and_a_wrong_key_fails(self, tmp_path):
        events = [
            ("C", "selection_frozen", {"survivors_sha256": "s"}),
            ("C", "open", {}),
            ("final_test", "sealed", {}),
        ]
        log = self.write_custody(tmp_path, events)
        document = {"outcome": confirm.CONFIRMED, "digests": {"survivors": "s"}}
        assert claims_audit.Audit(
            tmp_path, document=document, key=KEY
        ).custodial() == self.finding(
            CUSTODY, "pass", f"{len(log.entries)} entries, chain verified"
        )
        with pytest.raises(errors.ScmleError) as caught:
            sealed.Journal(tmp_path / claims_audit.CUSTODY_FILE, "wrong-key")
        bad = claims_audit.Audit(
            tmp_path, document=document, key="wrong-key"
        ).custodial()
        assert bad == self.finding(CUSTODY, "fail", str(caught.value))
        decision = claims_audit.Audit(tmp_path, key="wrong-key").audit()
        assert decision == self.finding(DECISION, "fail", str(caught.value))
        coverage = tmp_path / coverage_run.CLAIM_FILE
        coverage.write_text("{}", encoding="utf-8")
        assert claims_audit.Audit(
            tmp_path, key="wrong-key"
        ).corroborate() == self.finding(COVERAGE, "fail", str(caught.value))
        assert (
            claims_audit.Audit(tmp_path, key="wrong-key").verify().ok is False
        )

    def test_decision_files_without_a_registration_are_an_older_run(
        self, tmp_path
    ):
        assert claims_audit.Audit(tmp_path, key=KEY).audit() is None
        self.write_custody(tmp_path, [("C", "sealed", {})])
        assert claims_audit.Audit(tmp_path, key=KEY).audit() is None
        (tmp_path / reports.DECISION_FILES[0]).write_text(
            "{}", encoding="utf-8"
        )
        assert claims_audit.Audit(tmp_path, key=KEY).audit() == self.finding(
            DECISION,
            "skipped",
            "the run registered no decision file hashes (older run)",
        )

    def test_decision_files_registration_counts_and_joins_problems(
        self, tmp_path
    ):
        folder = tmp_path
        names = reports.DECISION_FILES
        for name in names[:3]:
            (folder / name).write_text(
                json.dumps({"n": name}), encoding="utf-8"
            )
        digests = reports.Folder(path=folder).hashsums()
        self.write_custody(
            folder,
            [
                (
                    "final_test",
                    reports.REGISTRATION_EVENT,
                    {"files": digests},
                )
            ],
        )
        assert claims_audit.Audit(folder, key=KEY).audit() == self.finding(
            DECISION, "pass", "3 file(s) hash to the registration"
        )
        (folder / names[0]).write_text("{}", encoding="utf-8")
        (folder / names[1]).unlink()
        failed = claims_audit.Audit(folder, key=KEY).audit()
        assert failed == self.finding(
            DECISION,
            "fail",
            f"{names[0]}: differs from the registered hash; {names[1]}: missing",
        )
        self.write_custody(
            folder,
            [
                (
                    "final_test",
                    reports.REGISTRATION_EVENT,
                    {"files": digests},
                )
            ],
        )
        assert claims_audit.Audit(folder, key=KEY).audit() == self.finding(
            DECISION, "fail", "the decision files were registered twice"
        )

    def test_a_decision_registration_without_files_registers_nothing(
        self, tmp_path
    ):
        self.write_custody(
            tmp_path, [("final_test", reports.REGISTRATION_EVENT, {})]
        )
        assert claims_audit.Audit(tmp_path, key=KEY).audit() == self.finding(
            DECISION, "pass", "0 file(s) hash to the registration"
        )

    @staticmethod
    def claim_registration(folder, claim, registrations=1):
        (folder / coverage_run.CLAIM_FILE).write_text(
            json.dumps(claim), encoding="utf-8"
        )
        digest = signing.Signer.digest(claim)
        events = [
            ("final_test", coverage_run.REGISTRATION_EVENT, {"sha256": digest})
        ] * registrations
        TestClaimsAuditMutants.write_custody(folder, events)
        return digest

    def test_coverage_claim_findings_are_exact(self, tmp_path):
        assert claims_audit.Audit(tmp_path, key=KEY).corroborate() is None
        claim = {"levels": [0.9]}
        digest = self.claim_registration(tmp_path, claim)
        assert claims_audit.Audit(
            tmp_path, key=KEY
        ).corroborate() == self.finding(
            COVERAGE, "pass", "claim hash registered; the report names it"
        )
        report = tmp_path / coverage_run.REPORT_FILE
        report.write_text(
            json.dumps({"claim_sha256": digest}), encoding="utf-8"
        )
        assert (
            claims_audit.Audit(tmp_path, key=KEY).corroborate().status == "pass"
        )
        report.write_text(json.dumps({"claim_sha256": "x"}), encoding="utf-8")
        assert claims_audit.Audit(
            tmp_path, key=KEY
        ).corroborate() == self.finding(
            COVERAGE, "fail", "coverage_report.json: names another claim"
        )
        # Task 2.1: an unreadable report was reported as naming another claim.
        report.write_text("{bad", encoding="utf-8")
        assert (
            claims_audit.Audit(tmp_path, key=KEY)
            .corroborate()
            .detail.startswith("coverage_report.json: unreadable (")
        )
        (tmp_path / coverage_run.CLAIM_FILE).write_text(
            json.dumps({"levels": [0.5]}), encoding="utf-8"
        )
        assert (
            claims_audit.Audit(tmp_path, key=KEY)
            .corroborate()
            .detail.startswith(
                "coverage_claim.json: differs from the registered hash; "
                "coverage_report.json: unreadable ("
            )
        )

    def test_coverage_claim_registration_counts(self, tmp_path):
        self.claim_registration(tmp_path, {"levels": [0.9]}, registrations=2)
        assert claims_audit.Audit(
            tmp_path, key=KEY
        ).corroborate() == self.finding(
            COVERAGE, "fail", "2 registrations in the custody log"
        )
        other = tmp_path / "other"
        other.mkdir()
        (other / coverage_run.CLAIM_FILE).write_text("{}", encoding="utf-8")
        self.write_custody(other, [("C", "sealed", {})])
        assert claims_audit.Audit(other, key=KEY).corroborate() == self.finding(
            COVERAGE,
            "fail",
            "0 registrations in the custody log (no registration)",
        )
        bare = tmp_path / "bare"
        bare.mkdir()
        (bare / coverage_run.CLAIM_FILE).write_text("{}", encoding="utf-8")
        assert claims_audit.Audit(bare, key=KEY).corroborate() == self.finding(
            COVERAGE, "skipped", "custody_log.jsonl is not in the run"
        )

    def test_a_coverage_report_without_its_claim_file_fails(self, tmp_path):
        (tmp_path / coverage_run.REPORT_FILE).write_text("{}", encoding="utf-8")
        self.write_custody(tmp_path, [("C", "sealed", {})])
        found = claims_audit.Audit(tmp_path, key=KEY).corroborate()
        assert found.status == "fail"
        assert found.detail.startswith(
            "coverage_claim.json: missing or unreadable"
        )
        two = found.detail.split("; ")
        assert two[1] == "0 registrations in the custody log (no registration)"

    def test_coverage_confirmation_is_skipped_for_an_unevaluated_claim(
        self, tmp_path
    ):
        name = "coverage claim on C: registered, recomputed, status matches"
        ledger = types.SimpleNamespace(claims={})
        assert claims_audit.Audit(tmp_path, ledger=ledger).reconfirm() is None
        document = tmp_path / coverage_confirm.DOCUMENT
        document.write_text(
            json.dumps({"status": confirm.NOT_EVALUATED}), encoding="utf-8"
        )
        assert claims_audit.Audit(
            tmp_path, ledger=ledger
        ).reconfirm() == self.finding(
            name, "skipped", "the claim could not be tested on C"
        )
        document.write_text(json.dumps({"status": "x"}), encoding="utf-8")
        assert claims_audit.Audit(
            tmp_path, ledger=ledger
        ).reconfirm() == self.finding(
            name, "fail", "the claim is not registered in the ledger"
        )

    def test_control_findings_are_exact(self, run):
        ledger = claims_audit.Audit(run).rehydrate()
        name = "negative control matches the ledger"
        assert claims_audit.Audit(run, ledger=ledger).witness() == self.finding(
            name, "pass", "hash equal"
        )
        path = run / claims_audit.CONTROL_FILE
        path.write_text(json.dumps({"changed": 1}), encoding="utf-8")
        assert claims_audit.Audit(run, ledger=ledger).witness() == self.finding(
            name, "fail", "the file differs from the ledger's control row"
        )
        path.unlink()
        assert claims_audit.Audit(run, ledger=ledger).witness() == self.finding(
            name, "skipped", "no control file or no control row"
        )

    def test_attestations_are_skipped_without_both_files(self, run, tmp_path):
        name = "causal attestations verify"
        expected = self.finding(
            name, "skipped", "no causal claims or charter file"
        )
        assert claims_audit.Audit(run, key=KEY).vouch() == expected
        (run / claims_audit.CAUSAL_FILE).write_text("{}", encoding="utf-8")
        (run / claims_audit.CHARTER_FILE).unlink()
        assert claims_audit.Audit(run, key=KEY).vouch() == expected
        other = tmp_path / "other"
        other.mkdir()
        (other / claims_audit.CHARTER_FILE).write_text("{}", encoding="utf-8")
        assert claims_audit.Audit(other, key=KEY).vouch() == expected

    def test_verify_reports_the_chain_step_exactly(self, run, tmp_path):
        result = claims_audit.Audit(run, key=KEY).verify()
        ledger = claims_audit.Audit(run).rehydrate()
        assert result.directory == str(run)
        assert result.findings[0] == self.finding(
            CHAIN, "pass", f"{len(ledger.rows)} rows, head {ledger.head[:12]}"
        )
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(scmle.assurance.ledger.ledger.LedgerError) as caught:
            scmle.assurance.ledger.ledger.Ledger.load(
                empty / scmle.assurance.ledger.ledger.FILE_NAME
            )
        assert claims_audit.Audit(
            empty, key=KEY
        ).verify() == claims_audit.Verification(
            directory=str(empty),
            findings=(self.finding(CHAIN, "fail", str(caught.value)),),
        )

    def test_verify_stops_after_the_chain_when_claims_are_unreadable(self, run):
        (run / confirm.CLAIMS_FILE).unlink()
        result = claims_audit.Audit(run, key=KEY).verify()
        assert [f.name for f in result.findings] == [CHAIN, "claims file reads"]
        assert result.findings[1].status == "fail"
        assert result.findings[1].detail.startswith("cannot read ")

    def test_show_claim_reports_a_missing_or_present_check(
        self, run, monkeypatch
    ):
        ClaimsAudit.edit_claims(
            run,
            lambda d: d.update(
                claims=[{"identifier": "h1", "tier": "confirmed"}], outcome="o"
            ),
        )

        def ledger_with(check):
            result = types.SimpleNamespace(decision="d", level=0.5, check=check)
            spec = types.SimpleNamespace(encode=lambda: {"column": "c"})
            return types.SimpleNamespace(
                claims={},
                hypotheses={"h1": types.SimpleNamespace(spec=spec)},
                results={"h1": result},
            )

        monkeypatch.setattr(
            claims_audit.Audit, "rehydrate", lambda self: ledger_with(None)
        )
        bare = claims_audit.Audit(run).inspect("h1")
        assert bare["exploration"] == {
            "decision": "d",
            "level": "0.5",
            "check": None,
        }
        assert bare["hypothesis"] == {"column": "c"}
        held = types.SimpleNamespace(encode=lambda: {"p": 1})
        monkeypatch.setattr(
            claims_audit.Audit, "rehydrate", lambda self: ledger_with(held)
        )
        assert claims_audit.Audit(run).inspect("h1")["exploration"][
            "check"
        ] == {"p": 1}

    def test_registered_rows_of_an_unknown_kind_have_no_identification(
        self, tmp_path
    ):
        ledger = types.SimpleNamespace(
            claims={"x": {"kind": "other"}}, confirmation=None
        )
        row = claims_audit.Audit(tmp_path, ledger=ledger).enrolled()[0]
        assert row["identification"] is None
        assert row["tier"] == "unverified"

    def test_baseline_report_problems_name_the_mismatched_registration(
        self, tmp_path
    ):
        ledger = types.SimpleNamespace(
            claims={
                "base": {"kind": "baseline", "sha256": SHA},
                "cause": {"kind": "causal_primary", "sha256": "b" * 64},
            }
        )
        assert claims_audit.Audit(tmp_path, ledger=ledger).misnamed() == []
        report = tmp_path / claims_audit.BASELINE_FILE
        report.write_text(
            json.dumps({"digests": {"registration": SHA}}), encoding="utf-8"
        )
        assert claims_audit.Audit(tmp_path, ledger=ledger).misnamed() == []
        report.write_text(
            json.dumps({"digests": {"registration": "x"}}), encoding="utf-8"
        )
        assert claims_audit.Audit(tmp_path, ledger=ledger).misnamed() == [
            "base: report names another registration"
        ]

    def test_registered_claim_step_is_exact(self, tmp_path):
        name = "registered claims: files hash to the sealed ledger"
        self.registered_claim_run(tmp_path)
        ledger = claims_audit.Audit(tmp_path).rehydrate()
        document = claims_audit.Audit(tmp_path).recall()
        assert claims_audit.Audit(
            tmp_path, document=document, ledger=ledger
        ).check() == (self.finding(name, "pass", "2 claim(s), 2 file(s) bound"))
        bare = tmp_path / "bare"
        bare.mkdir()
        self.registered_claim_run(
            bare, baseline_report=False, causal_report=False
        )
        plain = claims_audit.Audit(
            bare,
            document=claims_audit.Audit(bare).recall(),
            ledger=claims_audit.Audit(bare).rehydrate(),
        ).check()
        assert plain == self.finding(
            name, "fail", "attachment hashes differ from the claims file"
        )

    def test_registered_claim_step_names_each_problem(self, tmp_path):
        name = "registered claims: files hash to the sealed ledger"
        ledger = types.SimpleNamespace(
            confirmation={"claims": {}, "attachments": {}},
            claims={"x": {"kind": "other", "sha256": "s"}},
        )
        document = {"registered_claims": {}, "attachments": {}}
        assert claims_audit.Audit(
            tmp_path, document=document, ledger=ledger
        ).check() == (
            self.finding(name, "fail", "x: registration hash differs")
        )
        skewed = {"registered_claims": {"y": 1}, "attachments": {"f": "h"}}
        assert claims_audit.Audit(
            tmp_path, document=skewed, ledger=ledger
        ).check() == self.finding(
            name,
            "fail",
            "claims file and confirmation row differ; "
            "x: registration hash differs; "
            "attachment hashes differ from the claims file",
        )
        stated = types.SimpleNamespace(
            confirmation={
                "claims": {"x": {"sha256": "other"}},
                "attachments": {"a.json": "h"},
            },
            claims={"x": {"kind": "other", "sha256": "s"}},
        )
        both = {
            "registered_claims": {"x": {"sha256": "other"}},
            "attachments": {},
        }
        assert claims_audit.Audit(
            tmp_path, document=both, ledger=stated
        ).check().detail == (
            "x: registration hash differs; a.json: missing; "
            "attachment hashes differ from the claims file"
        )

    def test_a_registered_coverage_claim_without_a_document_fails(
        self, tmp_path
    ):
        name = "coverage claim on C: registered, recomputed, status matches"
        ledger = types.SimpleNamespace(
            claims={coverage_confirm.CLAIM_ID: {"sha256": "s"}}
        )
        (tmp_path / coverage_confirm.DOCUMENT).write_text(
            json.dumps({"status": confirm.NOT_EVALUATED}), encoding="utf-8"
        )
        assert claims_audit.Audit(
            tmp_path, ledger=ledger
        ).reconfirm() == self.finding(
            name, "fail", "a registered claim has no evaluation document"
        )

    def test_attestations_of_a_causal_charter_without_attestors(self, run):
        name = "causal attestations verify"
        path = run / claims_audit.CHARTER_FILE
        sealing.File(path=path).inscribe(
            CharterCausal.causal_charter(), signing_key=KEY
        )
        (run / claims_audit.CAUSAL_FILE).write_text(
            json.dumps({"tier": "unverified"}), encoding="utf-8"
        )
        assert claims_audit.Audit(run, key=KEY).vouch() == self.finding(
            name, "pass", "0 attestation(s), none required"
        )
        bare = json.loads(path.read_text(encoding="utf-8"))["charter"]
        path.write_text(json.dumps(bare), encoding="utf-8")
        assert claims_audit.Audit(run, key=KEY).vouch() == self.finding(
            name, "pass", "0 attestation(s), none required"
        )
        (run / claims_audit.CAUSAL_FILE).write_text(
            json.dumps({"tier": "attested"}), encoding="utf-8"
        )
        raised = claims_audit.Audit(run, key=KEY).vouch()
        assert raised == self.finding(
            name,
            "fail",
            "tier above unverified but the charter names no attestors; "
            "tier above unverified with no accepted attestation",
        )

    def test_attestations_of_a_charter_without_a_causal_block(self, run):
        name = "causal attestations verify"
        (run / claims_audit.CAUSAL_FILE).write_text("{}", encoding="utf-8")
        assert claims_audit.Audit(run, key=KEY).vouch() == self.finding(
            name, "skipped", "the charter has no causal block"
        )
        path = run / claims_audit.CHARTER_FILE
        path.write_text(
            json.dumps({"charter": {"question": 1}}), encoding="utf-8"
        )
        broken = claims_audit.Audit(run, key=KEY).vouch()
        assert broken.name == name
        assert broken.status == "fail"

    def test_verify_passes_its_key_to_every_log_reading_step(self, run):
        ClaimsAudit.notarize(run, FOUR)
        self.claim_registration(run, {"levels": [0.9]})
        (run / coverage_confirm.DOCUMENT).write_text(
            json.dumps({"status": confirm.NOT_EVALUATED}), encoding="utf-8"
        )
        good = {
            f.name: f.status
            for f in claims_audit.Audit(run, key=KEY).verify().findings
        }
        assert good[DECISION] == "pass"
        assert good[COVERAGE] == "pass"
        assert good[CUSTODY] == "pass"
        assert (
            good["coverage claim on C: registered, recomputed, status matches"]
            == "skipped"
        )
        wrong = {
            f.name: f.status
            for f in claims_audit.Audit(run, key="wrong-key").verify().findings
        }
        assert wrong[DECISION] == "fail"
        assert wrong[COVERAGE] == "fail"
        assert wrong[CUSTODY] == "fail"

    def test_verify_names_its_directory_when_the_claims_cannot_be_read(
        self, run
    ):
        (run / confirm.CLAIMS_FILE).unlink()
        assert claims_audit.Audit(run, key=KEY).verify().directory == str(run)
