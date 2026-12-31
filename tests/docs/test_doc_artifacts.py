"""Guarantees of docs/ARTIFACTS.md that no other test enforced."""

import datetime
import json
import pathlib

import pandas
import pytest

from benchmarks import reliability
from scmle.api.erasure import holdings
from scmle.artifacts import bundle
from scmle.assurance.custody import sealed
from scmle.contracts import errors
from scmle.data.splitting.splitters import lockbox
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import vuln_gate
from scmle.pipeline.stages import assessment

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_FILES = (
    "pipeline.joblib",
    "schema.json",
    "reference.json",
    "conformal.json",
    "novelty.joblib",
    "model_manifest.json",
)
STEPS = (
    "python -m scmle.deploy.context check .",
    "python -m scmle.deploy.base_image resolve",
    "docker buildx build",
    "pip-audit --requirement",
    "python -m scmle.deploy.vuln_gate scan.json --policy vuln-policy.json",
    "python -m scmle.deploy.attest image",
)


# A feature value no digest, id or timestamp of a run record can contain.
MARKER = 0.918273645546372


class TestDocArtifacts:
    """The doc artifacts tests."""

    @pytest.fixture(scope="module")
    def folder(self, tmp_path_factory):
        """The run directory of one small, quick binary run.

        Returns:
            The path of the run directory.
        """
        directory = tmp_path_factory.mktemp("artifacts")
        # The default budget: under a 30 s budget a machine loaded by parallel
        # test shards skipped the optional conformal calibration, and the folder
        # this test reads lacked conformal.json.
        project = reliability.fast_project(
            reliability.binary_data(200), "y", directory
        )
        return pathlib.Path(project.run().directory)

    @pytest.fixture(scope="module")
    def service(self, tmp_path_factory):
        """A service folder exported from the handwritten reference model.

        Returns:
            The path of the service folder.
        """
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        target = tmp_path_factory.mktemp("service") / "service"
        packaging.Service.scaffold(
            parity.Model(spec=golden.spec).handwrite(),
            target,
            key="artifacts-doc-signing-key",
        )
        return target

    @staticmethod
    def read(path):
        """Parses a JSON file.

        Args:
            path: The file.

        Returns:
            The parsed document.
        """
        return json.loads(path.read_text(encoding="utf-8"))

    def test_the_decision_log_holds_included_rejected_and_deferred_choices(
        self, folder
    ):
        """Enforces docs/ARTIFACTS.md:26.

        Also enforces website/src/pages/docs/artifacts.astro:9.
        Also enforces website/src/pages/index.astro:213.
        Also enforces website/src/pages/docs/architecture.astro:32.
        """
        plan = self.read(folder / "diagnostics" / "decision_log.json")["plan"]
        assert {d["action"] for d in plan} == {"include", "reject", "defer"}
        assert all(d["technique"] and d["reason"] for d in plan)

    def test_without_criteria_the_release_evaluation_blocks(self, folder):
        """Enforces docs/ARTIFACTS.md:130.

        Also enforces website/src/pages/docs/artifacts.astro:74.
        Also enforces website/src/pages/docs/evidence.astro:82.
        """
        record = self.read(folder / "release_evaluation.json")
        assert record["status"] == "policy_not_declared"
        assert record["blocked"] is True and record["passed"] is False
        assert "not invented from observed metrics" in record["blockers"][0]

    def test_the_model_folder_is_checksummed_and_unsigned_needs_trust(
        self, folder
    ):
        """Enforces docs/ARTIFACTS.md:113.

        Also enforces website/src/pages/docs/artifacts.astro:130.
        """
        model = folder / "model"
        for name in MODEL_FILES:
            assert (model / name).is_file(), name
        files = self.read(model / "model_manifest.json")["files"]
        assert set(MODEL_FILES) - {"model_manifest.json"} <= set(files)
        with pytest.raises(errors.ArtifactError):
            bundle.Bundle.load(model)
        assert bundle.Bundle.load(model, trusted=True).info.files

    def test_the_custody_log_records_seal_issue_open_and_refusal(self):
        """Enforces docs/ARTIFACTS.md:43.

        Also enforces website/src/pages/docs/artifacts.astro:23.
        Also enforces website/src/pages/docs/qualification.astro:80.
        """
        log = sealed.Journal()
        rows = lockbox.Resident(
            pandas.DataFrame({"a": [123456.789, 2.0, 3.0]}),
            pandas.Series([0, 1, 0]),
            (10, 11, 12),
        )
        locker = sealed.Locker("C", rows, log)
        locker.commit("c", "l")
        token = locker.mint()
        locker.open(token, "confirmation", claims="c", ledger="l")
        with pytest.raises(errors.LeakageError):
            locker.open(token, "exploration", claims="c", ledger="l")
        events = [e["event"] for e in log.entries]
        assert events == ["sealed", "bound", "token_issued", "open", "denied"]
        for earlier, later in zip(log.entries, log.entries[1:], strict=False):
            assert later["prev"] == earlier["hash"]
        log.verify()
        assert "123456.789" not in json.dumps(log.entries)

    def test_build_sh_scans_resolves_builds_scans_and_attests_in_order(
        self, service
    ):
        """Enforces docs/ARTIFACTS.md:141.

        Also enforces website/src/pages/docs/artifacts.astro:82.
        """
        script = (service / "build.sh").read_text(encoding="utf-8")
        assert "set -euo pipefail" in script
        places = [script.index(step) for step in STEPS]
        assert places == sorted(places)
        ignored = (service / ".dockerignore").read_text(encoding="utf-8")
        assert ".env" in ignored.split()

    def test_the_shipped_gate_policy_blocks_high_with_one_dated_waiver(
        self, service
    ):
        """Enforces docs/ARTIFACTS.md:145.

        Also enforces website/src/pages/docs/artifacts.astro:86.
        """
        policy = self.read(service / "vuln-policy.json")
        assert policy == vuln_gate.DEFAULT_POLICY
        assert policy["fail_at_or_above"] == "HIGH"
        assert policy["exceptions"] == []
        (waiver,) = policy["unscanned_exceptions"]
        assert waiver["name"] == "scmle" and waiver["expires"]
        today = datetime.date(2026, 11, 5)

        def report(severity):
            finding = {
                "VulnerabilityID": "CVE-1",
                "PkgName": "openssl",
                "InstalledVersion": "3.0",
                "Severity": severity,
            }
            package = {"Name": "openssl", "Version": "3.0"}
            return {
                "Results": [
                    {"Packages": [package], "Vulnerabilities": [finding]}
                ]
            }

        assert not vuln_gate.Policy(document=policy, today=today).evaluate(
            report("HIGH")
        )["passed"]
        assert vuln_gate.Policy(document=policy, today=today).evaluate(
            report("MEDIUM")
        )["passed"]

    @pytest.fixture(scope="module")
    def watched(self, tmp_path_factory):
        """A quick run whose final stage is watched, with a planted value.

        Returns:
            The run directory and, in order, the stage calls seen: `measure`
            with the model it scored and `ship` with the model it was given and
            the one it returned.
        """
        directory = tmp_path_factory.mktemp("watched")
        data = reliability.binary_data(240)
        data.loc[5, "a"] = MARKER
        calls = []
        stage = assessment.Assessment
        measure, ship = stage.measure, stage.ship

        def measuring(self, context, pipeline, *rows):
            calls.append(("measure", pipeline))
            return measure(self, context, pipeline, *rows)

        def shipping(self, context, evaluated, rows, pseudolabels, due):
            served, record = ship(
                self, context, evaluated, rows, pseudolabels, due
            )
            calls.append(("ship", evaluated, served))
            return served, record

        # The refit on every row is skipped when it would not end before the
        # packaging reserve, so the run takes the default budget: a 30 s budget
        # left no time for the refit when the machine was loaded by parallel
        # test shards, and the docs claim is about the refit, not the budget.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(stage, "measure", measuring)
            patch.setattr(stage, "ship", shipping)
            project = reliability.fast_project(data, "y", directory)
            run = pathlib.Path(project.run().directory)
        return run, calls

    def test_the_test_score_is_of_the_fit_that_never_saw_the_test_rows(
        self, watched
    ):
        """Enforces docs/ARTIFACTS.md:25.

        Also enforces docs/READING_RESULTS.md:54-56 and its site copy,
        website/src/learn/reading-results.html:32.
        """
        run, calls = watched
        assert [call[0] for call in calls] == ["measure", "ship"]
        scored = calls[0][1]
        evaluated, served = calls[1][1:]
        assert scored is evaluated
        evaluation = self.read(run / "evaluation.json")
        shipped = evaluation["shipped"]
        rows = evaluation["rows"]
        assert shipped["refit"]
        assert served is not evaluated
        assert shipped["rows"] == rows["development"] + rows["test"]
        assert not shipped["reason"]

    def test_the_records_an_erasure_keeps_hold_no_row_value(self, watched):
        """Enforces docs/ARTIFACTS.md:193-194."""
        run = watched[0]
        kept = [run / name for name in sorted(holdings.CUSTODY)]
        kept += sorted((run.parent / "custody").glob("*.jsonl"))
        present = [path for path in kept if path.is_file()]
        names = {path.name for path in present}
        assert {
            "provenance.json",
            "dataset_manifest.json",
            "events.jsonl",
        } <= names
        for path in present:
            text = path.read_text(encoding="utf-8")
            assert repr(MARKER)[:12] not in text, path.name
