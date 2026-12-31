"""Single-word keys of the write-only contract records and policy parts.

Each record writes the approved vocabulary (scripts/vocabulary/rest.md, F3
and F8) while its Python fields keep their
names. Its `migrations` (or `spelling`) moves the written layout back to the
version-1 keys and up again, so a version-1 sample still reads where a
reader exists (`Trial.decode`, `Criteria`, `Evidence`), and identity
digests are computed on the version-1 anchor.
"""

import datetime
import pathlib

import pytest

from scmle.contracts import budgets
from scmle.contracts import capabilities
from scmle.contracts import data
from scmle.contracts import evaluation
from scmle.contracts import experiments
from scmle.contracts import explanations
from scmle.contracts import modalities
from scmle.contracts import observability
from scmle.contracts import performance
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.contracts.capabilities import axes

FIXTURES = pathlib.Path(__file__).parents[1] / "fixtures"
STAMP = "2026-10-20T10:00:00+00:00"


class ContractKeys:
    """Fixtures and helpers the contract keys tests share."""

    @staticmethod
    def resources():
        return capabilities.Resources(
            cores=2, memory=4.0, disk=1.0, rows=100, notes=("n",)
        )

    @staticmethod
    def coordinate():
        return capabilities.Coordinate(
            modality=axes.Modality.TABULAR,
            task=tasks.Task.BINARY,
            family="tree",
            evaluation=axes.Evaluation.CALIBRATED,
            uncertainty=axes.Uncertainty.CALIBRATED_PROBABILITY,
            fairness=axes.Fairness.GROUP_REPORT,
            explainability=axes.Explainability.FULL,
            inference=axes.Inference.LIBRARY,
        )

    @staticmethod
    def finding(identifier):
        return data.Finding(
            identifier=identifier,
            rule="rule.v1",
            severity=data.Severity.ERROR,
            confidence=0.9,
            scope={"columns": ["a"]},
            evidence={"message": "m"},
            remediation="review",
            owner="owner",
            reviewer="reviewer",
            disposition=data.Disposition.OPEN,
            blocking=True,
            timestamp=STAMP,
        )

    @staticmethod
    def manifest():
        return data.Manifest(
            identifier="ds_1",
            digests={"schema": "schema", "data": "data"},
            rows=10,
            columns=2,
            target="label",
            snapshot="snapshot-1",
            task="binary_classification",
            source=data.Origin(owner="ml-platform"),
        )

    @staticmethod
    def curation():
        return data.Curation(
            manifest=ContractKeys.manifest(),
            source=12,
            rows=10,
            read=0.25,
            streamed=False,
            notes=("note",),
            quality=(ContractKeys.finding("quality.a"),),
            risks=(ContractKeys.finding("risk.b"),),
            features={"numeric": ("amount",)},
            dropped={"email": "sensitive"},
        )

    @staticmethod
    def proof(stage):
        return modalities.Proof(stage=stage, links=("tests/x.py",))

    @staticmethod
    def observation(operation, elapsed=1.0):
        return performance.Observation(
            operation=operation,
            elapsed=elapsed,
            memory=1.0,
            samples=10,
            machine="m",
            observed=STAMP,
            software="s",
        )

    @staticmethod
    def run(identifier, elapsed=1.0):
        return performance.Run(
            identifier=identifier,
            observations=(
                ContractKeys.observation(performance.Operation.INGEST, elapsed),
            ),
        )

    @staticmethod
    def baseline():
        return performance.Baseline(
            runs=(ContractKeys.run("r1"), ContractKeys.run("r2"))
        )

    @staticmethod
    def records_by_kind():
        """One instance of each write-only record, its old and its new keys."""
        declaration = capabilities.Declaration(
            family="tree",
            status=axes.Status.EXPERIMENTAL,
            modalities=(axes.Modality.TABULAR,),
            extras=("core",),
            resources=ContractKeys.resources(),
            modes=("f",),
            links=("l",),
        )
        capability = capabilities.Capability(
            key=ContractKeys.coordinate(),
            status=axes.Status.SUPPORTED,
            extras=("core",),
            resources=ContractKeys.resources(),
            modes=("f",),
            links=("l",),
        )
        portrait = data.Portrait(
            manifest=ContractKeys.manifest(),
            statistics={},
            quality=("q",),
            risks=("r",),
            summary={},
            plan=data.Blueprint(
                numeric=("x",), categorical=(), extras=("raw",), cardinal=("c",)
            ),
            overview={"shape": {}},
            evidence=({"seed": 1},),
        )
        declared = modalities.Declaration(
            modality=modalities.Modality.TABULAR,
            status=modalities.Status.EXPERIMENTAL,
            evidence=(ContractKeys.proof(modalities.Phase.INGESTION),),
            extras=("core",),
            resources=ContractKeys.resources(),
            modes=("f",),
        )
        event = observability.Inference(
            request="req",
            run="run",
            model_fingerprint="model",
            outcome="ok",
            latency=2.0,
            timestamp=STAMP,
            fingerprint="payload",
            fields=("email",),
        )
        policy = observability.Requirements(
            retention=30,
            signals=(observability.Indicator.LATENCY,),
            fields=("email",),
            thresholds={"latency": 1.0},
        )
        budget = budgets.Budget(
            seconds={performance.Operation.INGEST: 2.0}, memory=1.0
        )
        return {
            "declaration": (
                declaration,
                {"model_family", "required_extras", "failure_modes"},
                {"family", "extras", "failures", "links"},
            ),
            "coordinate": (
                ContractKeys.coordinate(),
                {"model_family"},
                {"family"},
            ),
            "resources": (
                ContractKeys.resources(),
                {"cpu_cores", "memory_gb", "max_rows"},
                {"cpu", "memory", "disk", "gpu", "network", "rows"},
            ),
            "capability": (
                capability,
                {"required_extras", "evidence_links"},
                {"extras", "failures", "links"},
            ),
            "blueprint": (
                portrait.plan,
                {"extra_inputs", "high_cardinality"},
                {"extras", "cardinal"},
            ),
            "portrait": (
                portrait,
                {
                    "quality_findings",
                    "risk_findings",
                    "feature_plan",
                    "dataset",
                },
                {"findings", "plan", "statistics", "evidence"},
            ),
            "curation": (
                ContractKeys.curation(),
                {
                    "source_rows",
                    "profiled_rows",
                    "unresolved_blocking_findings",
                },
                {"rows", "read", "notes", "findings", "ready", "blockers"},
            ),
            "datasheet": (
                data.Datasheet.distill(ContractKeys.curation()),
                {"dataset_id", "intended_use", "out_of_scope", "generated_at"},
                {
                    "dataset",
                    "snapshot",
                    "use",
                    "excluded",
                    "review",
                    "generated",
                },
            ),
            "proof": (
                ContractKeys.proof(modalities.Phase.INGESTION),
                {"evidence_links"},
                {"links"},
            ),
            "modality": (
                declared,
                {"stage_evidence", "missing_stages"},
                {"evidence", "extras", "failures", "missing"},
            ),
            "inference": (
                event,
                {"request_id", "model_fingerprint", "latency_ms"},
                {"request", "run", "latency", "error", "redacted", "digests"},
            ),
            "requirements": (
                policy,
                {"retention_days", "alert_thresholds"},
                {"retention", "signals", "redacted", "thresholds"},
            ),
            "comparison": (
                ContractKeys.baseline().evaluate(ContractKeys.run("now")),
                {"baseline_run_count", "current_run_id"},
                {"baselines", "run", "regressions"},
            ),
            "baseline": (
                ContractKeys.baseline(),
                {"reference_runs", "max_relative_regression"},
                {"runs", "regression"},
            ),
            "budget": (budget, {"max_seconds"}, {"seconds", "memory"}),
        }


KINDS = sorted(ContractKeys.records_by_kind())


class TestContractKeys:
    """The contract keys tests."""

    @staticmethod
    def multiword(layout):
        """Every key with an underscore, at any depth of mappings."""
        found = set()
        for key, value in layout.items():
            if "_" in key and key != records.KEY:
                found.add(key)
            if isinstance(value, dict):
                found |= TestContractKeys.multiword(value)
        return found

    @pytest.mark.parametrize(
        "kind", ["coordinate", "resources", "proof", "requirements", "budget"]
    )
    def test_a_flat_record_writes_no_multi_word_key(self, kind):
        record = ContractKeys.records_by_kind()[kind][0]
        assert self.multiword(record.encode()) == set()

    def test_the_versioned_records_moved_to_version_two(self):
        registry = capabilities.Registry.seed()
        assert capabilities.VERSION == 2
        assert registry.encode()["schema_version"] == 2
        assert ContractKeys.curation().encode()["schema_version"] == 2
        assert (
            data.Datasheet.distill(ContractKeys.curation()).encode()[
                "schema_version"
            ]
            == 2
        )
        families = registry.encode()["model_families"]
        assert {"family", "extras", "failures", "links"} <= set(families[0])

    def test_the_grouped_keys_hold_the_right_values(self):
        written = ContractKeys.curation().encode()
        assert written["rows"] == {"source": 12, "profiled": 10}
        assert [f["identifier"] for f in written["findings"]["quality"]] == [
            "quality.a"
        ]
        assert written["blockers"] == ["quality.a", "risk.b"]
        event = ContractKeys.records_by_kind()["inference"][0].encode()
        assert event["digests"] == {"model": "model", "payload": "payload"}

    @staticmethod
    def trial():
        return experiments.Trial(
            identifier="trial_001",
            model="logistic",
            status=experiments.Termination.FAILED,
            metric="roc_auc",
            score=0.7,
            deviation=0.1,
            folds=[0.6, 0.8],
            seconds=1.5,
            error="boom",
            failure={"type": "ValueError"},
            access=[{"rows": 3}],
            evaluation={"folds": 2},
            training=[0.9, 0.9],
        )

    def test_a_trial_writes_the_new_keys_and_reads_both_versions(self):
        written = self.trial().encode()
        assert {
            "identifier",
            "model",
            "score",
            "deviation",
            "folds",
            "seconds",
            "access",
            "evaluation",
            "training",
        } <= set(written)
        assert self.multiword(written) == set()
        assert experiments.Trial.decode(written) == self.trial()

    @staticmethod
    def policy():
        return evaluation.Criteria.model_validate_json(
            (
                FIXTURES / "records" / "contracts" / "evaluation_policy.json"
            ).read_text()
        )

    def test_a_policy_writes_the_new_keys_at_every_depth(self):
        written = self.policy().model_dump(mode="json")
        assert written["schema_version"] == 2
        assert {"metric", "small"} <= set(written)
        assert set(written["small"]) == {"warning", "blocking"}
        assert {"confidence", "coverage", "rows"} <= set(written["uncertainty"])
        assert {"metrics", "diagnostics", "fairness", "evidence"} == set(
            written["release"]
        )
        assert set(written["explanations"]["stability"]) == {
            "required",
            "threshold",
        }
        assert self.multiword(written) == set()
        assert evaluation.Criteria.model_validate(written) == self.policy()

    def test_a_policy_keeps_its_field_names_in_code(self):
        loaded = self.policy()
        assert loaded.metric == loaded.model_dump()["metric"]
        assert loaded.small.warning >= 1
        assert loaded.release.metrics

    @staticmethod
    def evidence():
        return explanations.Evidence(
            model_fingerprint="model",
            bundle_digest="bundle",
            input_fingerprint="payload",
            snapshot=explanations.Snapshot(
                identifier="d", version="1", digest="sha"
            ),
            lineage=explanations.Lineage(version=1, fingerprint="g"),
            method=explanations.Method(name="permutation", parameters={}),
            output={"features": []},
            timestamp=datetime.datetime(2026, 10, 20, tzinfo=datetime.UTC),
            software="0.1",
            uncertainty={"method": "none"},
            stability={"score": 1.0},
            limitations=("associational",),
            caveat="not causal",
            clearance=explanations.Clearance(
                decision="redacted", reason="r", redacted=("email",)
            ),
            links=(explanations.Link(relation="r", uri="artifact://x"),),
        )
