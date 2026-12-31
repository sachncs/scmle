"""The business trail: build, verify, and each seeded defect it must catch.

The fixtures are copies of the committed trail, which was built from
a real run of the Titanic extract. A seeded defect edits one retained record
in the copy and re-seals it, so the only thing the verifier can object to is
the defect.
"""

import copy
import hashlib
import json
import pathlib
import shutil

import pytest

from scmle import cli
from scmle.contracts import signing
from scmle.trail import chain
from scmle.trail import inputs
from scmle.trail import outcomes
from scmle.trail import records
from scmle.trail import show
from scmle.trail import trace

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "tests" / "fixtures" / "trail_sample"
KEYS = json.loads((EVIDENCE / "keys.json").read_text(encoding="utf-8"))


class Trail:
    """Fixtures and helpers the trail tests share."""

    @staticmethod
    def reseal(folder):
        """Re-derives and re-chains the trail after a seeded edit."""
        return chain.Chain(folder, KEYS).seal()

    @staticmethod
    def audit_rows(folder):
        """The registry audit rows."""
        return records.File(folder / "retained/registry/audit.jsonl").scan()

    @staticmethod
    def write_rows(path, rows):
        """Writes JSON lines."""
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )

    @staticmethod
    def promotion_row(rows):
        """The champion promotion row of the audit log."""
        return next(
            r
            for r in rows
            if r.get("action") == "promote" and r.get("alias") == "champion"
        )

    @staticmethod
    def kinds(report):
        """The set of finding kinds."""
        return {finding.kind for finding in report.findings}


class TestTrail:
    """The trail tests."""

    @pytest.fixture
    def folder(self, tmp_path):
        """A writable copy of the committed trail folder."""
        target = tmp_path / "trail"
        shutil.copytree(EVIDENCE / "trail", target)
        return target

    @staticmethod
    def edit_json(path, change):
        """Applies ``change`` to the JSON document at ``path``."""
        document = json.loads(path.read_text(encoding="utf-8"))
        change(document)
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    def test_the_committed_trail_verifies_from_its_own_folder(self):
        report = chain.Chain(EVIDENCE / "trail", KEYS).verify()
        assert report.ok, [f.encode() for f in report.findings]
        assert report.steps == len(trace.KINDS)

    def test_every_step_names_the_records_it_rests_on(self, folder):
        document = records.File(folder / records.TRAIL_FILE).read()
        assert [s["kind"] for s in document["steps"]] == list(trace.KINDS)
        for step in document["steps"]:
            for relative, held in step["records"].items():
                path = (
                    folder / relative
                    if relative == records.INPUTS
                    else folder / records.RETAINED / relative
                )
                assert records.File(path).checksum() == held

    def test_the_joins_hold_across_the_records(self, folder):
        document = records.File(folder / records.TRAIL_FILE).read()
        facts = {s["kind"]: s["facts"] for s in document["steps"]}
        charter = facts["question"]["charter_hash"]
        assert document["charter_hash"] == charter
        assert facts["deployment"]["charter_hash"] == charter
        content = facts["selection"]["content"]
        assert facts["approval"]["content"] == content
        assert facts["deployment"]["scope"].startswith(content)

    def test_the_reports_are_deterministic(self, folder):
        first = chain.Chain(folder, KEYS).verify()
        second = chain.Chain(folder, KEYS).verify()
        assert first == second
        stored = records.File(folder / records.EXPLORATORY).read()
        body = {k: v for k, v in stored.items() if k != "sha256"}
        assert stored["sha256"] == signing.Signer.digest(body)

    def test_the_trail_digest_is_the_canonical_signer_digest(self, folder):
        """The trail hashes with `Signer.digest`, the bytes its own copy hashed.

        Its former copy was SHA-256 over compact, key-sorted ASCII JSON; the
        same digest of a value with non-ASCII text, nested lists and floats, and
        every step hash and report digest of the committed trail, agree with it.
        """
        value = {"b": [1, 2.5, {"z": None}], "a": "caf\u00e9 \u2013 \u03c0"}
        formula = hashlib.sha256(
            json.dumps(
                value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
        ).hexdigest()
        assert signing.Signer.digest(value) == formula
        document = records.File(folder / records.TRAIL_FILE).read()
        for step in document["steps"]:
            body = {k: v for k, v in step.items() if k != "hash"}
            assert signing.Signer.digest(body) == step["hash"]
        for name in (records.EXPLORATORY, records.EXPERIMENTS):
            stored = records.File(folder / name).read()
            body = {k: v for k, v in stored.items() if k != "sha256"}
            assert signing.Signer.digest(body) == stored["sha256"]

    def test_a_report_edited_after_sealing_is_not_reproducible(self, folder):
        self.edit_json(
            folder / records.EXPERIMENTS,
            lambda d: d.__setitem__("selected_model", "dummy"),
        )
        assert trace.MISMATCH in Trail.kinds(chain.Chain(folder, KEYS).verify())

    def test_a_deleted_record_is_a_missing_link(self, folder):
        (folder / "retained/deployment/deployment_ledger.jsonl").unlink()
        assert trace.MISSING_LINK in Trail.kinds(
            chain.Chain(folder, KEYS).verify()
        )
        assert trace.MISSING_LINK in Trail.kinds(Trail.reseal(folder))

    def test_a_step_removed_and_rechained_is_a_missing_link(self, folder):
        path = folder / records.TRAIL_FILE
        document = records.File(path).read()
        document["steps"] = [
            s for s in document["steps"] if s["kind"] != "approval"
        ]
        document["steps"] = chain.Chain.link(
            tuple(
                {k: v for k, v in s.items() if k not in ("prev", "hash")}
                for s in document["steps"]
            )
        )
        document["head"] = document["steps"][-1]["hash"]
        document["builder_signature"] = chain.Chain(folder, KEYS).sign(
            KEYS["analyst"], document["head"], document["retained"]
        )
        records.File(path).write(document)
        report = chain.Chain(folder, KEYS).verify()
        assert trace.MISSING_LINK in Trail.kinds(report)
        assert any(f.step == "approval" for f in report.findings)

    def test_a_trail_of_another_format_is_refused(self, folder):
        path = folder / records.TRAIL_FILE
        self.edit_json(path, lambda d: d.update(format=1))
        report = chain.Chain(folder, KEYS).verify()
        assert any(
            f.kind == trace.MISMATCH
            and f.detail == "trail.json has format 1; this build reads format 2"
            for f in report.findings
        )

    def test_an_edited_step_breaks_the_chain(self, folder):
        path = folder / records.TRAIL_FILE
        self.edit_json(
            path, lambda d: d["steps"][2]["facts"].update(signed=False)
        )
        assert trace.BROKEN_CHAIN in Trail.kinds(
            chain.Chain(folder, KEYS).verify()
        )

    def test_an_edited_deployment_ledger_row_breaks_its_chain(self, folder):
        path = folder / "retained/deployment/deployment_ledger.jsonl"
        rows = records.File(path).scan()
        rows[2]["body"]["cases"] = 1
        Trail.write_rows(path, rows)
        assert trace.BROKEN_CHAIN in Trail.kinds(Trail.reseal(folder))

    def test_an_edited_claim_ledger_row_breaks_its_chain(self, folder):
        path = folder / "retained/run/hypothesis_ledger.jsonl"
        rows = records.File(path).scan()
        rows[3]["body"]["source"] = "edited"
        Trail.write_rows(path, rows)
        assert trace.BROKEN_CHAIN in Trail.kinds(Trail.reseal(folder))

    def test_a_record_replaced_after_sealing_is_tampered(self, folder):
        self.edit_json(
            folder / "retained/run/evaluation.json",
            lambda d: d["metrics"].update(roc_auc=0.99),
        )
        assert trace.TAMPERED in Trail.kinds(chain.Chain(folder, KEYS).verify())

    def test_an_unsigned_stakeholder_section_is_an_unsigned_step(self, folder):
        self.edit_json(
            folder / records.INPUTS,
            lambda d: d["stakeholder"].pop("signature"),
        )
        report = Trail.reseal(folder)
        assert trace.UNSIGNED in Trail.kinds(report)
        assert any(f.step == "stakeholder" for f in report.findings)

    def test_a_wrong_reviewer_key_is_an_unsigned_step(self, folder):
        wrong = dict(KEYS, reviewer="not-the-reviewer-key")
        report = chain.Chain(folder, wrong).verify()
        assert trace.UNSIGNED in Trail.kinds(report)

    def test_an_unsigned_charter_is_an_unsigned_step(self, folder):
        self.edit_json(
            folder / "retained/run/analysis_charter.json",
            lambda d: d.update(signature=None),
        )
        report = Trail.reseal(folder)
        assert trace.UNSIGNED in Trail.kinds(report)
        assert any(f.step == "question" for f in report.findings)

    def test_a_promotion_without_a_signature_is_an_unsigned_step(self, folder):
        path = folder / "retained/registry/audit.jsonl"
        rows = Trail.audit_rows(folder)
        Trail.promotion_row(rows)["approval_record"].pop("signature")
        Trail.write_rows(path, rows)
        report = Trail.reseal(folder)
        assert trace.UNSIGNED in Trail.kinds(report)

    def test_a_promotion_with_no_approval_is_an_unapproved_step(self, folder):
        # Enforces docs/TRAIL.md:66.
        # Enforces website/src/learn/trail.html:29.
        path = folder / "retained/registry/audit.jsonl"
        rows = [
            r for r in Trail.audit_rows(folder) if r.get("action") != "promote"
        ]
        Trail.write_rows(path, rows)
        assert trace.UNAPPROVED in Trail.kinds(Trail.reseal(folder))

    def test_self_approval_is_an_unapproved_step(self, folder):
        # Enforces docs/TRAIL.md:66.
        # Enforces website/src/learn/trail.html:29.
        path = folder / "retained/registry/audit.jsonl"
        rows = Trail.audit_rows(folder)
        record = Trail.promotion_row(rows)["approval_record"]
        record["reviewer"] = records.File(folder / records.INPUTS).read()[
            "builder"
        ]
        record.pop("signature")
        record["signature"] = signing.Signer(key=KEYS["reviewer"]).mac(record)
        Trail.write_rows(path, rows)
        report = Trail.reseal(folder)
        assert trace.UNAPPROVED in Trail.kinds(report)
        assert trace.UNSIGNED not in Trail.kinds(report)

    def test_an_approval_of_another_bundle_is_not_accepted(self, folder):
        # Enforces docs/TRAIL.md:66.
        # Enforces website/src/learn/trail.html:29.
        path = folder / "retained/registry/audit.jsonl"
        rows = Trail.audit_rows(folder)
        record = Trail.promotion_row(rows)["approval_record"]
        record["content"] = "0" * 64
        record.pop("signature")
        record["signature"] = signing.Signer(key=KEYS["reviewer"]).mac(record)
        Trail.write_rows(path, rows)
        assert trace.UNAPPROVED in Trail.kinds(Trail.reseal(folder))

    def test_outcomes_outside_the_approved_expectation_are_reported(
        self, folder
    ):
        def worsen(feed):
            for batch in feed["batches"]:
                batch["label"] = [1] * len(batch["label"])
                batch["probability"] = [0.0] * len(batch["probability"])

        self.edit_json(
            folder / "retained/deployment/observed_outcomes.json", worsen
        )
        report = Trail.reseal(folder)
        assert trace.OUTSIDE in Trail.kinds(report)
        tracking = records.File(folder / records.OUTCOME_TRACKING).read()
        assert tracking["status"] == outcomes.ABOVE
        assert "not a forecast" in tracking["uncertainty"]

    def test_a_feed_that_disagrees_with_the_ledger_is_reported(self, folder):
        def drop(feed):
            feed["batches"][0]["label"].pop()
            feed["batches"][0]["probability"].pop()
            feed["batches"][0]["case_ids"].pop()

        self.edit_json(
            folder / "retained/deployment/observed_outcomes.json", drop
        )
        assert trace.MISMATCH in Trail.kinds(Trail.reseal(folder))

    def test_a_failed_quality_threshold_is_reported(self, folder):
        path = folder / records.INPUTS
        record = records.File(path).read()
        record["reviewer"]["thresholds"][0]["value"] = 10**6
        path.write_text(
            json.dumps(inputs.Inputs(record=record).sign(KEYS), indent=2)
            + "\n",
            encoding="utf-8",
        )
        report = Trail.reseal(folder)
        assert trace.NOT_MET in Trail.kinds(report)
        assert trace.UNSIGNED not in Trail.kinds(report)

    def test_a_record_changed_after_the_reviewer_signed_is_reported(
        self, folder
    ):
        self.edit_json(
            folder / "retained/run/feasibility.json",
            lambda d: d.update(verdict="feasible"),
        )
        assert trace.TAMPERED in Trail.kinds(Trail.reseal(folder))

    def test_the_charter_hash_must_agree_across_records(self, folder):
        self.edit_json(
            folder / "retained/framing/framing_draft.json",
            lambda d: d.update(charter_hash="1" * 64),
        )
        assert trace.IDENTITY in Trail.kinds(Trail.reseal(folder))

    def test_inputs_structure_problems_are_listed(self):
        record = copy.deepcopy(
            records.File(EVIDENCE / "trail" / records.INPUTS).read()
        )
        assert inputs.Inputs(record=record).lint() == []
        record["stakeholder"].pop("expectation")
        record["reviewer"]["thresholds"][0]["op"] = "~"
        found = inputs.Inputs(record=record).lint()
        assert any("expectation" in item for item in found)
        assert any("operator" in item for item in found)

    def test_the_interval_and_the_status_follow_the_expectation(self):
        costs = {"c_00": 0.0, "c_01": 5.0, "c_10": 1.0, "c_11": 0.0}
        assert outcomes.Costs(cells=costs).optimise() == pytest.approx(1 / 6)
        feed = {
            "threshold": 1 / 6,
            "batches": [
                {"batch": 0, "probability": [0.9] * 40, "label": [1] * 40}
            ],
        }
        expectation = {"low": 0.0, "high": 0.5}
        assert (
            outcomes.Costs(cells=costs).track(feed, expectation, 10)["status"]
            == "within"
        )
        assert (
            outcomes.Costs(cells=costs).track(feed, expectation, 100)["status"]
            == "insufficient"
        )
        feed["batches"][0]["probability"] = [0.0] * 40
        assert (
            outcomes.Costs(cells=costs).track(feed, expectation, 10)["status"]
            == "above"
        )
        low_range = {"low": 9.0, "high": 10.0}
        feed["batches"][0]["probability"] = [0.9] * 40
        assert (
            outcomes.Costs(cells=costs).track(feed, low_range, 10)["status"]
            == "below"
        )
        assert (
            outcomes.Costs(cells=costs).track(None, expectation, 10)["status"]
            == "absent"
        )

    def test_show_prints_every_step(self, folder):
        text = show.Page.read(folder).render()
        for title in trace.TITLES.values():
            assert title in text
        assert "Predict `survived`" in text

    def test_cli_verify_and_show(self, folder, tmp_path, capsys):
        keys = tmp_path / "keys.json"
        keys.write_text(json.dumps(KEYS), encoding="utf-8")
        assert (
            cli.Registry.main(
                ["trail", "verify", str(folder), "--keys", str(keys)]
            )
            == 0
        )
        assert cli.Registry.main(["trail", "show", str(folder)]) == 0
        assert "Trail for" in capsys.readouterr().out
        (folder / "retained/deployment/deployment_ledger.jsonl").unlink()
        code = cli.Registry.main(
            ["trail", "verify", str(folder), "--keys", str(keys)]
        )
        assert code == cli.EXIT_FAILED
        assert "missing_link" in capsys.readouterr().out

    def test_cli_build_reproduces_the_committed_trail(self, folder, tmp_path):
        keys = tmp_path / "keys.json"
        keys.write_text(json.dumps(KEYS), encoding="utf-8")
        base = folder / records.RETAINED
        rebuilt = tmp_path / "rebuilt"
        code = cli.Registry.main(
            [
                "trail",
                "build",
                str(rebuilt),
                "--run",
                str(base / "run"),
                "--framing",
                str(base / "framing"),
                "--registry",
                str(base / "registry"),
                "--deployment",
                str(base / "deployment"),
                "--inputs",
                str(folder / records.INPUTS),
                "--keys",
                str(keys),
            ]
        )
        assert code == 0
        assert (rebuilt / records.TRAIL_FILE).read_text() == (
            folder / records.TRAIL_FILE
        ).read_text()

    def test_the_committed_evidence_says_what_was_not_run(self):
        summary = json.loads((EVIDENCE / "summary.json").read_text())
        assert summary["independent_reviewer"] is False
        assert summary["production_traffic"] is False
        assert summary["cloud"] is False
        text = " ".join(summary["not_run"])
        for word in (
            "reviewer who did not build",
            "production traffic",
            "AWS or GCP",
        ):
            assert word in text

    def test_a_deployment_row_of_the_wrong_kind_is_a_broken_chain(
        self, tmp_path
    ):
        # ERR-20: the body check now raises KindError, an InputError; the
        # ledger turns it into its own MisuseError as it did the TypeError, so
        # the handler's behaviour is unchanged and the row stays a finding.
        from scmle.assurance.ledger import ledger

        content = {
            "seq": 0,
            "kind": "open",
            "body": [1],
            "prev": ledger.GENESIS,
        }
        row = dict(content, hash=signing.Signer.digest(content))
        path = (
            tmp_path / records.RETAINED / "deployment/deployment_ledger.jsonl"
        )
        path.parent.mkdir(parents=True)
        Trail.write_rows(path, [row])
        tracer = trace.Tracer(tmp_path, {})
        tracer.deployment()
        found = [f for f in tracer.findings if f.kind == trace.BROKEN_CHAIN]
        assert found and "malformed open row 0" in found[0].detail

    def test_each_outcome_status_raises_its_own_problems(self):
        measured = {
            "mean_cost": 2.0,
            "interval": [1.5, 2.5],
            "approved_range": [0.0, 1.0],
        }
        assert set(outcomes.Status.labels) == {
            outcomes.WITHIN,
            outcomes.ABOVE,
            outcomes.BELOW,
            outcomes.INSUFFICIENT,
            outcomes.ABSENT,
        }
        assert (
            outcomes.Status.read({"status": outcomes.WITHIN}).problems() == ()
        )
        ((kind, message),) = outcomes.Status.read(
            {"status": outcomes.ABOVE, **measured}
        ).problems()
        assert kind == trace.OUTSIDE
        assert "2.000 (95% interval 1.500 to 2.500) is above" in message
        for status in (outcomes.INSUFFICIENT, outcomes.ABSENT):
            ((kind, message),) = outcomes.Status.read(
                {"status": status, "cases": 0}
            ).problems()
            assert kind == trace.MISSING_LINK
            assert message.startswith(f"outcome status is {status}:")
