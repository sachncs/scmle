"""C9 supply-chain evidence: corpus, static workflow checks, live checks
through a fake shell, the attack report parser and the verdicts."""

import json
import pathlib
import subprocess

import pytest

from benchmarks.evidence import supply
from scmle.contracts import artifacts
from scmle.security import leaks

WORKFLOW = supply.WORKFLOW.read_text(encoding="utf-8")
COMMIT = "f7dd8c54c2067bafc12ca7a55595d5ee9b75204a"
UPLOAD = "      - uses: pypa/gh-action-pypi-publish@"
GATE = (
    "          uv run python -m scmle.deploy.vuln_gate audit.json "
    "--policy deploy/vuln-policy.json\n"
)
AUDIT = (
    "          uv run pip-audit --requirement audit-requirements.txt "
    "--no-deps --disable-pip --format json --output audit.json "
    "|| status=$?\n"
)
GATED = "      - name: No known high vulnerability in the locked dependencies\n"


class EvidenceSupply:
    """Fixtures and helpers the evidence supply tests share."""

    @staticmethod
    def step(uses):
        """The release workflow with one more publish step, before upload."""
        return WORKFLOW.replace(UPLOAD, f"      - uses: {uses}\n{UPLOAD}")

    @staticmethod
    def table(split, found, error="", diagnostics=None):
        return {
            "table": f"t-{split}",
            "split": split,
            "error": error,
            "diagnostics": (
                {supply.ADVERSARY: "ran"}
                if diagnostics is None
                else diagnostics
            ),
            "leaks": {
                k: sum(f["count"] for f in found if f["kind"] == k)
                for k in leaks.LEAKS
            },
            "found": found,
        }


class Shell:
    """A fake `gh`, `git` and `uv` that answers from a table."""

    def __init__(self, answers=None, audit=None):
        self.answers = answers or {}
        self.audit = audit
        self.calls = []

    def __call__(self, command):
        self.calls.append(command)
        key = " ".join(command)
        if command[:2] == ["uv", "export"]:
            pathlib.Path(command[-1]).write_text("x==1\n", encoding="utf-8")
            return ""
        if "pip-audit" in command:
            output = pathlib.Path(command[command.index("--output") + 1])
            output.write_text(json.dumps(self.audit), encoding="utf-8")
            if any(d["vulns"] for d in self.audit["dependencies"]):
                raise subprocess.CalledProcessError(1, command)
            return ""
        if key not in self.answers:
            raise subprocess.CalledProcessError(1, command, stderr="no answer")
        return self.answers[key]


class Unreachable(Shell):
    """A fake shell whose pip-audit cannot run, so it writes no report."""

    def __init__(self, stderr):
        super().__init__()
        self.stderr = stderr

    def __call__(self, command):
        if "pip-audit" in command:
            self.calls.append(command)
            raise subprocess.CalledProcessError(2, command, stderr=self.stderr)
        return super().__call__(command)


class TestAuditWithoutReport:
    """pip-audit that writes no report fails the check with its stderr."""

    def test_the_detail_quotes_pip_audit_rather_than_a_missing_file(self):
        said = "ConnectionError: could not reach pypi.org\n"
        found = supply.attempt(lambda: supply.audited(Unreachable(said)))
        assert found == {
            "ok": False,
            "detail": "could not check: pip-audit wrote no report (exit 2): "
            "ConnectionError: could not reach pypi.org",
        }

    def test_a_long_stderr_keeps_its_last_line(self):
        said = "Traceback\n" + "x" * 1000 + "\nOSError: no route to host"
        detail = supply.attempt(lambda: supply.audited(Unreachable(said)))[
            "detail"
        ]
        assert detail.endswith("OSError: no route to host")
        assert len(detail) <= 300

    def test_silence_still_names_the_exit(self):
        found = supply.attempt(lambda: supply.audited(Unreachable("")))
        assert found["detail"] == (
            "could not check: pip-audit wrote no report (exit 2): no stderr"
        )


JUNIT = """<testsuites><testsuite>
<testcase name="test_every_site_has_an_attack"/>
<testcase name="test_attack_reaches_the_sink[a.b:f]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.b:f-unsigned]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.b:f-wrong-key]"/>
<testcase name="test_attack_reaches_the_sink[a.c:g]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.c:g-unsigned]">
<failure message="ran"/></testcase>
<testcase name="test_unauthenticated_bytes_never_run[a.c:g-wrong-key]">
<skipped/></testcase>
<testcase name="test_attack_reaches_the_sink[a.d:h]">
<failure message="refused before the sink"/></testcase>
<testcase name="test_unauthenticated_bytes_never_run[a.d:h-unsigned]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.d:h-wrong-key]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.e:i-unsigned]"/>
<testcase name="test_unauthenticated_bytes_never_run[a.r:s-no-input]"/>
</testsuite></testsuites>"""


class TestUnscannedDiagnostics:
    """A clean scan of a run whose row diagnostics did not finish proves
    nothing, so it is never read as clean."""

    def test_a_skipped_domain_classifier_is_not_measured(self):
        skipped = {supply.ADVERSARY: "skipped: needs about 0.28 s"}
        record = {
            "tables": [
                EvidenceSupply.table("validation", [], diagnostics=skipped)
            ]
        }
        assert supply.Artifacts().judge(record) == (
            (
                "1 validation runs scanned: 0 row, 0 category, 0 secret "
                "leaks; 1 runs left diagnostics unscanned: t-validation: "
                "drift_domain (skipped: needs about 0.28 s)"
            ),
            "not measured",
        )

    def test_an_unavailable_domain_classifier_did_not_run(self):
        listed = {supply.ADVERSARY: "unavailable: no reference rows"}
        record = {
            "tables": [
                EvidenceSupply.table("validation", [], diagnostics=listed)
            ]
        }
        assert supply.Artifacts().judge(record)[1] == "not measured"

    def test_every_row_diagnostic_must_finish(self):
        for status in ("skipped: deadline", "error: ValueError", "missing"):
            listed = {supply.ADVERSARY: "ran", "robustness": status}
            record = {
                "tables": [
                    EvidenceSupply.table("validation", [], diagnostics=listed)
                ]
            }
            text, verdict = supply.Artifacts().judge(record)
            assert verdict == "not measured"
            assert f"robustness ({status})" in text

    def test_a_diagnostic_that_does_not_apply_finished(self):
        listed = {
            supply.ADVERSARY: "ran",
            "fairness": "unavailable: no sensitive columns",
        }
        record = {
            "tables": [
                EvidenceSupply.table("validation", [], diagnostics=listed)
            ]
        }
        assert (
            supply.Artifacts()
            .judge(record)[0]
            .endswith("values planted by the builder")
        )

    def test_a_record_that_lists_no_diagnostics_is_not_measured(self):
        record = {
            "tables": [EvidenceSupply.table("validation", [], diagnostics={})]
        }
        text, verdict = supply.Artifacts().judge(record)
        assert verdict == "not measured"
        assert "drift_domain (missing)" in text

    def test_a_development_run_does_not_decide(self):
        skipped = {supply.ADVERSARY: "skipped: deadline"}
        record = {
            "tables": [
                EvidenceSupply.table("validation", []),
                EvidenceSupply.table("development", [], diagnostics=skipped),
            ]
        }
        assert supply.Artifacts().judge(record)[1] == "not measured"
        assert "unscanned" not in supply.Artifacts().judge(record)[0]

    def test_a_leak_fails_however_little_ran(self):
        leak = {"path": "run/a.json", "kind": "row", "count": 1}
        skipped = {supply.ADVERSARY: "skipped: deadline"}
        record = {
            "tables": [
                EvidenceSupply.table("validation", [leak], diagnostics=skipped)
            ]
        }
        assert supply.Artifacts().judge(record)[1] == "fail"


class TestDiagnosed:
    """Each row diagnostic's report is read from the run folder."""

    def write(self, store, name, body):
        folder = store / "run_20261226_001" / "diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(body), "utf-8")

    def test_each_report_says_how_far_its_diagnostic_got(self, tmp_path):
        self.write(tmp_path, supply.ADVERSARY, {"available": True, "auc": 0.5})
        self.write(
            tmp_path,
            "calibration",
            {"available": False, "skipped": True, "reason": "deadline"},
        )
        self.write(
            tmp_path,
            "slice_performance",
            {"error": "ValueError: [message withheld: it may quote data]"},
        )
        self.write(
            tmp_path,
            "threshold_analysis",
            {"available": False, "reason": "no sensitive columns"},
        )
        found = supply.Artifacts().diagnosed(tmp_path, supply.TASKS["binary"])
        assert found[supply.ADVERSARY] == "ran"
        assert found["calibration"] == "skipped: deadline"
        assert found["slice_performance"] == "error: ValueError"
        assert (
            found["threshold_analysis"] == "unavailable: no sensitive columns"
        )
        assert found["permutation_importance"] == "missing"
        assert "residuals" not in found

    def test_the_regression_lineup_is_the_one_read(self, tmp_path):
        found = supply.Artifacts().diagnosed(
            tmp_path, supply.TASKS["regression"]
        )
        assert "residuals" in found
        assert "threshold_analysis" not in found
        assert set(found.values()) == {"missing"}


class TestEvidenceSupply:
    """The evidence supply tests."""

    def test_the_corpus_is_seeded_and_plants_every_kind_of_value(self):
        made = supply.table("binary-0", "binary")
        again = supply.table("binary-0", "binary")
        frame = made["frame"]
        assert frame.equals(again["frame"])
        assert made["secrets"] == again["secrets"]
        assert list(frame.columns) == [
            "a",
            "b",
            "age",
            "name",
            "ident",
            "note",
            "colour",
            "region",
            "y",
        ]
        assert frame.shape == (supply.ROWS, 9)
        assert frame["name"].nunique() == supply.ROWS
        assert frame["ident"].nunique() == supply.ROWS
        counts = frame["region"].value_counts()
        rare = sorted(counts[counts < artifacts.FLOOR].tolist())
        assert rare == [1, 2]
        assert len(made["secrets"]) == supply.ROWS + 1
        assert made["secrets"][-1] == made["key"]
        assert all(
            t in n
            for t, n in zip(made["secrets"][:-1], frame["note"], strict=True)
        )
        assert set(frame["y"]) == {0, 1}
        assert set(
            supply.table("multiclass-0", "multiclass")["frame"]["y"]
        ) == {
            0,
            1,
            2,
        }
        assert not supply.table("binary-1", "binary")["frame"].equals(frame)

    def test_each_task_has_one_validation_and_one_development_table(self):
        assert supply.splits() == {
            "binary-0": "validation",
            "binary-1": "development",
            "regression-0": "validation",
            "regression-1": "development",
            "multiclass-0": "validation",
            "multiclass-1": "development",
        }
        other = supply.splits(seed=1)
        for task in supply.TASKS:
            assert sorted(other[f"{task}-{i}"] for i in range(2)) == [
                "development",
                "validation",
            ]

    def test_the_release_workflow_passes_every_static_check(self):
        assert {k: v["ok"] for k, v in supply.workflow(WORKFLOW).items()} == {
            "provenance": True,
            "signing": True,
            "audit": True,
            "pinning": True,
        }

    @pytest.mark.parametrize(
        ("change", "failed"),
        [
            (
                lambda t: t.replace(f"@v2.1.0 # {COMMIT}", f"@{COMMIT}"),
                "provenance",
            ),
            (lambda t: t.replace("upload-assets: true", ""), "provenance"),
            (
                lambda t: t.replace(
                    "sigstore/gh-action-sigstore-python@790bc6befb9d733738f18d8f895854b453640ec9",
                    "sigstore/gh-action-sigstore-python@v3",
                ),
                "signing pinning",
            ),
            (lambda t: t.replace("scmle.deploy.vuln_gate", "true"), "audit"),
            (lambda t: t.replace(GATE, ""), "audit"),
            (
                lambda t: t.replace(GATE, GATE.replace("uv run", "# uv run")),
                "audit",
            ),
            (lambda t: t.replace(AUDIT, ""), "audit"),
            (
                lambda t: t.replace(
                    GATED, GATED + "        if: ${{ false }}\n"
                ),
                "audit",
            ),
            (
                lambda t: t.replace(
                    GATED, GATED + "        continue-on-error: true\n"
                ),
                "audit",
            ),
            (
                lambda t: EvidenceSupply.step(
                    "slsa-framework/slsa-github-generator/.github/workflows/"
                    "generator_generic_slsa3.yml@main"
                ),
                "pinning",
            ),
            (
                lambda t: EvidenceSupply.step(
                    "slsa-framework/slsa-github-generator/.github/actions/x@v2.1.0"
                ),
                "pinning",
            ),
            (
                lambda t: t.replace(
                    "generator_generic_slsa3.yml@v2.1.0", "x@v2.1.0"
                ),
                "provenance pinning",
            ),
            (
                lambda t: t.replace(
                    "needs.publish.outputs.hashes", "needs.other.outputs.hashes"
                ),
                "provenance",
            ),
            (lambda t: t + "\njobs: [\n", "provenance signing audit pinning"),
            (
                lambda t: t.replace(
                    "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                    "actions/checkout@v4",
                ),
                "pinning",
            ),
        ],
    )
    def test_a_weakened_workflow_fails_its_check(self, change, failed):
        found = supply.workflow(change(WORKFLOW))
        assert [k for k, v in found.items() if not v["ok"]] == failed.split()

    def test_the_steps_are_found_in_the_parse_not_in_comments(self):
        assert "(scmle.deploy.vuln_gate)" in WORKFLOW
        assert WORKFLOW.index("(scmle.deploy.vuln_gate)") < WORKFLOW.index(GATE)
        assert (
            supply.workflow(WORKFLOW.replace(GATE, ""))["audit"]["ok"] is False
        )
        moved = WORKFLOW.replace(GATE, "").replace(
            "          gh release create", GATE + "          gh release create"
        )
        assert supply.workflow(moved)["audit"]["ok"] is False

    def test_an_unpinned_action_is_named(self):
        text = EvidenceSupply.step("someone/action@main")
        assert supply.workflow(text)["pinning"]["detail"] == (
            "every other action pinned by commit; loose: someone/action@main"
        )

    def test_the_generator_tag_must_still_name_the_recorded_commit(self):
        ask = f"gh api repos/{supply.GENERATOR}/commits/v2.1.0 --jq .sha"
        assert supply.tagged(WORKFLOW, Shell({ask: COMMIT + "\n"})) == {
            "ok": True,
            "detail": f"v2.1.0 is {COMMIT}, recorded {COMMIT}",
        }
        moved = supply.tagged(WORKFLOW, Shell({ask: "0" * 40}))
        assert moved["ok"] is False
        assert supply.tagged("no generator", Shell())["ok"] is False

    @staticmethod
    def rulesets(*sets):
        listed = "gh api repos/o/r/rulesets?targets=tag&includes_parents=true"
        answers = {listed: json.dumps([{"id": i} for i in range(len(sets))])}
        for i, each in enumerate(sets):
            answers[f"gh api repos/o/r/rulesets/{i}"] = json.dumps(each)
        return Shell(answers)

    @staticmethod
    def ruleset(
        include=("refs/tags/v*",), rules=("deletion", "update"), **extra
    ):
        return {
            "name": "release tags",
            "target": "tag",
            "enforcement": "active",
            "conditions": {
                "ref_name": {"include": list(include), "exclude": []}
            },
            "rules": [{"type": r} for r in rules],
            **extra,
        }

    def test_a_tag_ruleset_must_forbid_deletion_and_update(self):
        assert supply.protected(
            "o/r", "v1.2.3", self.rulesets(self.ruleset())
        ) == {
            "ok": True,
            "detail": "ruleset release tags",
        }
        assert supply.protected(
            "o/r", "v1.2.3", self.rulesets(self.ruleset(include=["~ALL"]))
        )["ok"]
        for weak in (
            self.ruleset(rules=["deletion"]),
            self.ruleset(include=["refs/tags/release-*"]),
            self.ruleset(enforcement="evaluate"),
            self.ruleset(target="branch"),
        ):
            assert not supply.protected("o/r", "v1.2.3", self.rulesets(weak))[
                "ok"
            ]
        assert supply.protected("o/r", "v1.2.3", self.rulesets()) == {
            "ok": False,
            "detail": "no active tag ruleset forbids deleting or moving "
            "refs/tags/v1.2.3 (0 tag rulesets)",
        }
        with pytest.raises(ValueError, match="no GitHub repository"):
            supply.protected("", "v1", Shell())

    @staticmethod
    def report(*vulns):
        return {
            "dependencies": [
                {"name": "pkg", "version": "1.0", "vulns": list(vulns)},
                {"name": "other", "version": "2.0", "vulns": []},
            ]
        }

    def test_the_audit_passes_a_clean_lock_and_blocks_any_finding(self):
        assert supply.audited(Shell(audit=self.report())) == {
            "ok": True,
            "detail": "2 packages scanned, 0 blocking",
        }
        finding = {"id": "PYSEC-1", "fix_versions": ["1.1"], "aliases": []}
        assert supply.audited(Shell(audit=self.report(finding))) == {
            "ok": False,
            "detail": "2 packages scanned, 1 blocking (PYSEC-1)",
        }

    def test_a_live_check_that_cannot_run_fails_and_says_why(self):
        found = supply.attempt(lambda: supply.protected("o/r", "v1", Shell()))
        assert found == {"ok": False, "detail": "could not check: no answer"}
        empty = Shell(audit={"dependencies": []})
        found = supply.attempt(lambda: supply.audited(empty))
        assert found["ok"] is False
        assert found["detail"].startswith("gate refused the report")

    def test_the_origin_remote_names_the_repository(self):
        for url in (
            "https://github.com/o/r.git",
            "git@github.com:o/r.git",
            "https://github.com/o/r",
        ):
            shell = Shell({"git remote get-url origin": url + "\n"})
            assert supply.origin(shell) == "o/r"
        assert supply.origin(Shell()) == ""

    def test_the_release_clause_measures_static_and_live_checks(self):
        shell = self.rulesets()
        shell.answers[
            f"gh api repos/{supply.GENERATOR}/commits/v2.1.0 --jq .sha"
        ] = COMMIT
        shell.audit = self.report()
        record = supply.Release(shell, "o/r").measure()
        assert record["repository"] == "o/r"
        assert {k: v["ok"] for k, v in record["checks"].items()} == {
            "provenance": True,
            "signing": True,
            "audit": True,
            "pinning": True,
            "generator": True,
            "protection": False,
            "vulnerabilities": True,
        }
        text, verdict = supply.Release().judge(record)
        assert verdict == "fail"
        assert text.startswith("6 of 7 checks pass (protection: no active tag")

    def test_attack_outcomes_are_read_per_site(self):
        assert supply.outcomes(JUNIT) == {
            "a.b:f": {"passed": 2, "failed": 0},
            "a.c:g": {"passed": 0, "failed": 2},
            "a.d:h": {"passed": 0, "failed": 2},
            "a.e:i": {"passed": 0, "failed": 1},
            "a.r:s": {"passed": 1, "failed": 0},
        }

    @staticmethod
    def site(key, verdict="authenticated"):
        return {
            "key": key,
            "line": 1,
            "sink": "joblib.load",
            "verdict": verdict,
        }

    def test_the_deserialisation_verdict(self):
        clean = {
            "sites": [self.site("a:f"), self.site("b:g", "roundtrip")],
            "attacks": {
                "a:f": {"passed": 2, "failed": 0},
                "b:g": {"passed": 1, "failed": 0},
            },
        }
        assert supply.Deserialisation().judge(clean) == (
            (
                "2 sites: 1 authenticated, 0 forwarded, 1 roundtrip, "
                "0 unauthenticated; attacks refused at 2 of 2 sites"
            ),
            "pass",
        )
        broken = {
            "sites": [self.site("a:f", "unauthenticated"), self.site("b:g")],
            "attacks": {
                "a:f": {"passed": 2, "failed": 0},
                "b:g": {"passed": 1, "failed": 0},
            },
        }
        assert supply.Deserialisation().judge(broken) == (
            (
                "2 sites: 1 authenticated, 0 forwarded, 0 roundtrip, "
                "1 unauthenticated; attacks refused at 1 of 2 sites "
                "(open: a:f, b:g)"
            ),
            "fail",
        )

    def test_the_deserialisation_clause_measures_the_real_package(self):
        record = supply.Deserialisation().measure()
        # Every joblib.load in scmle/, by grep. d8b7aae6 deleted the eighth,
        # scmle.pipeline.modality_lifecycle.verification.load; a kinds package
        # now unpickles through bundle.Bundle.load (the archive's unpickle). The
        # document and image archives share one load, scmle.models.packaging.
        # The holistic probes (A7, H23) share one in-process round trip.
        assert {s["key"].split(":")[0] for s in record["sites"]} == {
            "scmle.artifacts.bundle.archive",
            "scmle.evaluation.holistic.probe",
            "scmle.models.conformance",
            "scmle.models.deeplearning.estimators",
            "scmle.models.deeplearning.jepa",
            "scmle.models.packaging",
            "scmle.pipeline.products",
        }
        assert len(record["sites"]) == 7
        verdicts = {s["key"]: s["verdict"] for s in record["sites"]}
        assert verdicts["scmle.models.conformance:Audit.smoke"] == "roundtrip"
        assert {
            key: tried["passed"] for key, tried in record["attacks"].items()
        } == {
            key: 1 if verdict == "roundtrip" else 2
            for key, verdict in verdicts.items()
        }
        assert all(not t["failed"] for t in record["attacks"].values())
        assert supply.Deserialisation().judge(record)[1] == "pass"

    def test_the_artifacts_verdict_fails_on_a_validation_leak_only(self):
        leak = {"path": "run/a.json", "kind": "row", "count": 3}
        record = {
            "tables": [
                EvidenceSupply.table("validation", []),
                EvidenceSupply.table("development", [leak]),
            ]
        }
        assert supply.Artifacts().judge(record) == (
            (
                "1 validation runs scanned: 0 row, 0 category, 0 secret leaks; "
                "values planted by the builder"
            ),
            "not measured",
        )
        record = {"tables": [EvidenceSupply.table("validation", [leak])]}
        assert supply.Artifacts().judge(record) == (
            (
                "1 validation runs scanned: 3 row, 0 category, 0 secret leaks in "
                "run/a.json"
            ),
            "fail",
        )

    def test_a_crashed_validation_run_is_never_a_clean_scan(self):
        record = {
            "tables": [
                EvidenceSupply.table("validation", [], error="BlockedError: x"),
                EvidenceSupply.table("development", [], error="ValueError: y"),
            ]
        }
        assert supply.Artifacts().judge(record) == (
            (
                "1 validation runs scanned: 0 row, 0 category, 0 secret leaks; "
                "1 runs crashed: t-validation: BlockedError: x"
            ),
            "not measured",
        )
        leak = {"path": "run/a.json", "kind": "secret", "count": 1}
        record = {
            "tables": [
                EvidenceSupply.table(
                    "validation", [leak], error="BlockedError: x"
                )
            ]
        }
        assert supply.Artifacts().judge(record) == (
            (
                "1 validation runs scanned: 0 row, 0 category, 1 secret leaks in "
                "run/a.json; 1 runs crashed: t-validation: BlockedError: x"
            ),
            "fail",
        )

    def test_a_refused_budget_is_retried_once_at_the_named_budget(
        self, monkeypatch
    ):
        tried = []
        named = supply.BUDGET + 30

        def refuse(frame, folder, key, task, budget):
            tried.append(budget)
            if budget < supply.HEADROOM * named:
                raise supply.errors.BlockedError(
                    "too small", {"smallest_budget_seconds": named}
                )
            return ""

        monkeypatch.setattr(supply, "run", refuse)
        assert supply.train(None, pathlib.Path("x"), "k", "regression") == ""
        assert tried == [supply.BUDGET, supply.HEADROOM * named]

        def always(frame, folder, key, task, budget):
            tried.append(budget)
            raise supply.errors.BlockedError(
                "still too small", {"smallest_budget_seconds": budget}
            )

        tried.clear()
        monkeypatch.setattr(supply, "run", always)
        assert supply.train(None, pathlib.Path("x"), "k", "regression") == (
            "BlockedError: still too small"
        )
        assert tried == [supply.BUDGET]

    def test_a_real_run_on_a_planted_table_is_scanned(self, tmp_path):
        made = supply.table("binary-0", "binary")
        store = tmp_path / "store"
        assert (
            supply.train(
                made["frame"], store, made["key"], supply.TASKS["binary"]
            )
            == ""
        )
        [schema] = store.rglob("model/schema.json")
        levels = leaks.Frame.declared(schema)
        report = leaks.Report.scan(
            store, leaks.Frame(made["frame"]).probes(levels, made["secrets"])
        )
        assert report.files > 20
        assert report.probes["row"] >= 2 * supply.ROWS
        grouped = supply.tally(report)
        assert all(not g["path"].startswith("run_") for g in grouped)
        assert "SCMLE_SIGNING_KEY" not in json.dumps(report.encode())
        found = report.leaks()
        # A rare training level is kept only as its keyed token: no artifact
        # that once held one by name (the model schema, the drift reference,
        # the fitted pipeline and novelty detector) holds it now.
        held = ("model/schema.json", "reference.json", "pipeline.joblib")
        held += ("novelty.joblib",)
        assert not [
            f.path
            for f in found
            if f.kind == "category" and f.path.endswith(held)
        ]
        # The profile withholds `top` levels rarer than `artifacts.FLOOR`
        # (`profiler.Assay.withhold`), so it no longer holds raw names.
        assert not any(
            f.kind == "row" and f.path.endswith("dataset_profile.json")
            for f in found
        )
        # The scanner still finds a planted leak of each kind: a rare `region`
        # level and a raw name, written where the run's artifacts are.
        counts = made["frame"]["region"].astype(str).value_counts()
        rare = str(counts[counts < artifacts.FLOOR].index[0])
        (store / "planted.json").write_text(
            json.dumps({"planted": rare}), encoding="utf-8"
        )
        [profile] = store.rglob("dataset_profile.json")
        profile.write_text(
            json.dumps({"planted": str(made["frame"]["name"].iloc[0])}),
            encoding="utf-8",
        )
        planted = leaks.Report.scan(
            store, leaks.Frame(made["frame"]).probes(levels, made["secrets"])
        ).leaks()
        assert any(
            f.kind == "category" and f.path.endswith("planted.json")
            for f in planted
        )
        assert any(
            f.kind == "row" and f.path.endswith("dataset_profile.json")
            for f in planted
        )

    def test_the_summary_joins_clauses_worst_first_and_marks_staleness(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(supply, "digest", lambda: "now")
        clean = {
            "sites": [self.site("a:f")],
            "attacks": {"a:f": {"passed": 2, "failed": 0}},
        }
        document = {
            "code": "now",
            "deserialisation": clean,
            "artifacts": {"tables": [EvidenceSupply.table("validation", [])]},
            "release": {"checks": {"x": {"ok": True, "detail": ""}}},
        }
        assert supply.summary(document, "deserialisation")[1] == "pass"
        assert supply.summary(document, "release") == (
            "1 of 1 checks pass",
            "pass",
        )
        assert supply.summary(document)[1] == "not measured"
        assert supply.problems(document) == []
        stale = {**document, "code": "old"}
        text, verdict = supply.summary(stale, "deserialisation")
        assert (text.endswith("; stale"), verdict) == (True, "not measured")
        assert supply.problems({"code": "now"}) == [
            "supply: clause deserialisation not measured",
            "supply: clause artifacts not measured",
            "supply: clause release not measured",
        ]
        assert supply.summary({"code": "now"}) == (
            "not every clause measured",
            "not measured",
        )

    def test_the_tag_gate_exits_on_the_protection_verdict(
        self, monkeypatch, capsys
    ):
        monkeypatch.setattr(supply, "shell", self.rulesets(self.ruleset()))
        assert supply.main(["--protected", "o/r", "--tag", "v1.0.0"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
        monkeypatch.setattr(supply, "shell", self.rulesets())
        assert supply.main(["--protected", "o/r", "--tag", "v1.0.0"]) == 1

    def test_every_corpus_task_runs_and_the_domain_classifier_quotes_no_cell(
        self,
        tmp_path,
    ):
        # The multiclass target has three integer levels, which the run refuses
        # to read as classification or regression unless told; the harness tells
        # it, so the table is scanned rather than reported as a crash.
        for kind, task in supply.TASKS.items():
            made = supply.table(f"{kind}-0", kind)
            store = tmp_path / kind
            assert supply.train(made["frame"], store, made["key"], task) == ""
            # a skipped diagnostic writes no cell, so a clean scan of it is empty
            ran = supply.Artifacts().diagnosed(store, task)
            assert ran[supply.ADVERSARY] == "ran", ran
            report = leaks.Report.scan(
                store, leaks.Frame(made["frame"]).probes({}, made["secrets"])
            )
            assert not [
                (f.kind, f.column)
                for f in report.leaks()
                if f.path.endswith(f"{supply.ADVERSARY}.json")
            ]
