"""Tests for Card v3: filled from the holistic assessment, reconciled (N2).

Each test that needs an assessment defines demonstration probes after
emptying `Probe.registry` (`monkeypatch`) and hands that registry to the
lineup, so no real probe runs.
"""

import dataclasses
import json
import types

import pytest

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.governance import findings
from scmle.governance import model_card
from tests import planted

RECORD = {
    "schema_version": 1,
    "run_id": "run_1",
    "software_version": "1.0.0",
    "config_hash": "sha256:c",
    "dataset": {
        "snapshot_id": "snap_1",
        "dataset_id": "ds_1",
        "data_hash": "sha256:d",
        "raw_source_hash": None,
    },
    "model": {"manifest_sha256": "sha256:x"},
    "environment": {"python": "3.14.0", "platform": "linux"},
    "signature": {"present": False},
}


class ModelCard:
    """Fixtures and helpers the model card tests share."""

    @staticmethod
    def define(
        label, codes, facet, *, outcome=verdict.Status.PASS, detail=None
    ):
        class Made(probe.Probe):
            __qualname__ = f"Made{label}"
            name = label
            ids = codes
            axis = facet
            cost = verdict.Cost.CHEAP
            tasks = diagnostics.EVERYTHING
            citations = ("[1]",)

            def assess(self, inputs):
                del inputs
                return self.issue(
                    outcome,
                    statistic=0.1,
                    low=0.05,
                    high=0.15,
                    threshold=verdict.Ceiling(name="parity", value=0.1),
                    detail=detail or {},
                )

        return Made

    @staticmethod
    def conduct(**changes):
        lineup = assessment.Lineup.choose(registry=probe.Probe.registry)
        return assessment.Assessment.conduct(
            planted.Planted.binary().inputs(),
            allowance=60.0,
            lineup=lineup,
            **changes,
        )

    @staticmethod
    def build(assessed=None, record=RECORD):
        manifest = types.SimpleNamespace(identifier="ds_1", snapshot="snap_1")
        plan = types.SimpleNamespace(features=("amount",), text=(), extras=())
        profile = types.SimpleNamespace(plan=plan)
        bundle = types.SimpleNamespace(
            info=types.SimpleNamespace(
                model="m", version="v1", metric="roc_auc"
            ),
            schema=types.SimpleNamespace(task="binary_classification"),
        )
        return model_card.Card.assemble(
            manifest=manifest,
            profile=profile,
            bundle=bundle,
            fingerprint="sha256:x",
            assessed=assessed,
            provenance=record,
            reporting=model_card.Reporting.answer({}, {}),
        )

    @pytest.fixture
    def lineup(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",), verdict.Axis.CORRECTNESS)
        self.define(
            "fairness_parity",
            ("C1",),
            verdict.Axis.FAIRNESS,
            outcome=verdict.Status.FAIL,
            detail={
                "comparisons": 2,
                "pvalue": 0.01,
                "rates": {"a": 0.2, "b": 0.4},
                "missing": float("nan"),
                "privileged": "group=1",
                "flagged": True,
            },
        )
        self.define("coverage_marginal", ("J9",), verdict.Axis.CALIBRATION)
        self.define("corruption_severity", ("I6",), verdict.Axis.SHIFT)
        self.define("additivity", ("H1",), verdict.Axis.EXPLAINABILITY)
        self.define("determinism", ("M1",), verdict.Axis.REPRODUCIBILITY)
        self.define("latency", ("M3",), verdict.Axis.REPRODUCIBILITY)


class TestFill(ModelCard):
    def test_every_section_is_held_and_each_verdict_placed(self, lineup):
        card = self.build(self.conduct())
        sections = card.evidence.sections
        assert tuple(sections) == findings.MEASURED
        names = {
            section: [entry.name for entry in entries]
            for section, entries in sections.items()
        }
        assert names["performance"] == ["heldout"]
        assert names["fairness"] == ["fairness_parity"]
        assert names["uncertainty"] == ["coverage_marginal"]
        assert names["robustness"] == ["corruption_severity"]
        assert names["explanations"] == ["additivity"]
        assert names["privacy"] == []
        assert names["resources"] == ["latency"]
        assert names["provenance"] == ["determinism"]

    def test_the_fairness_gap_is_stated_with_its_interval(self, lineup):
        card = self.build(self.conduct())
        (entry,) = card.evidence.sections["fairness"]
        stated = {item.field: item.value for item in entry.statements}
        # The bar the probe used and the per-group gaps are stated;
        # non-finite numbers, text and booleans are not.
        assert stated == {
            "statistic": 0.1,
            "low": 0.05,
            "high": 0.15,
            "threshold": 0.1,
            "comparisons": 2.0,
            "pvalue": 0.01,
            "rates.a": 0.2,
            "rates.b": 0.4,
        }
        assert entry.status is verdict.Status.FAIL
        assert entry.bar == "parity"

    def test_a_changed_per_group_gap_no_longer_reconciles(self, lineup):
        assessed = self.conduct()
        card = self.build(assessed)
        changed = dict(assessed.verdicts)
        found = changed["fairness_parity"]
        changed["fairness_parity"] = dataclasses.replace(
            found, detail={**found.detail, "rates": {"a": 0.25, "b": 0.4}}
        )
        moved = dataclasses.replace(assessed, verdicts=changed)
        result = card.reconcile(moved).reconciliation
        assert result.outcome.status is verdict.Status.FAIL
        causes = {(item.field, item.cause) for item in result.mismatches}
        assert ("rates.a", "value") in causes
        assert ("rates.b", "stale") in causes

    def test_a_changed_bar_no_longer_reconciles(self, lineup):
        assessed = self.conduct()
        card = self.build(assessed)
        changed = dict(assessed.verdicts)
        changed["fairness_parity"] = dataclasses.replace(
            changed["fairness_parity"],
            threshold=verdict.Ceiling(name="parity", value=0.05),
        )
        moved = dataclasses.replace(assessed, verdicts=changed)
        result = card.reconcile(moved).reconciliation
        assert ("threshold", "value") in {
            (item.field, item.cause) for item in result.mismatches
        }

    def test_every_number_reconciles_with_the_assessment(self, lineup):
        assessed = self.conduct()
        card = self.build(assessed)
        found = card.evidence.reconciliation
        assert found is not None
        assert found.outcome.status is verdict.Status.PASS
        assert found.mismatches == ()
        assert found.missing == ()
        assert found.unstated == ()
        again = card.reconcile(assessed)
        assert again.reconciliation == found
        card_ruling = [r for r in card.evidence.rulings if r.gate == "card"]
        assert card_ruling
        assert card_ruling[0].status is verdict.Status.PASS

    def test_a_changed_verdict_no_longer_reconciles(self, lineup):
        assessed = self.conduct()
        card = self.build(assessed)
        changed = dict(assessed.verdicts)
        changed["heldout"] = dataclasses.replace(
            changed["heldout"], statistic=0.2
        )
        moved = dataclasses.replace(assessed, verdicts=changed)
        found = card.reconcile(moved).reconciliation
        assert found.outcome.status is verdict.Status.FAIL
        assert {item.cause for item in found.mismatches} == {"value", "stale"}

    def test_coverage_lists_failures_first_and_opt_outs_are_kept(self, lineup):
        card = self.build(
            self.conduct(
                waivers={"fairness": "no protected attribute in scope"},
                optouts={"H1": "additive model"},
            )
        )
        ranks = [row.status.rank for row in card.evidence.coverage]
        assert ranks == sorted(ranks)
        assert card.evidence.coverage[0].status is verdict.Status.FAIL
        assert card.evidence.waivers == {
            "fairness": "no protected attribute in scope"
        }
        assert card.evidence.optouts == {"H1": "additive model"}
        assert "reconciliation" in {r.name for r in card.evidence.coverage}

    def test_blocking_gates_are_named_in_the_limitations(self, lineup):
        card = self.build(self.conduct())
        assert card.evidence.blocked is True
        (last,) = card.limitations[3:]
        assert last.startswith("The default release gates block this release")
        blocking = sorted(r.gate for r in card.evidence.rulings if r.blocking)
        assert ", ".join(blocking) in last


class TestRecord(ModelCard):
    def test_without_an_assessment_the_status_is_unknown(self):
        card = self.build()
        assert card.evidence.reconciliation is None
        assert card.evidence.blocked is None
        assert card.limitations[-1] == findings.UNKNOWN
        assert all(not entries for entries in card.evidence.sections.values())

    def test_the_provenance_record_is_restated(self):
        card = self.build()
        assert card.provenance == model_card.Lineage(
            run="run_1",
            software="1.0.0",
            configuration="sha256:c",
            dataset="ds_1",
            snapshot="snap_1",
            data="sha256:d",
            source=None,
            python="3.14.0",
            platform="linux",
            signed=False,
        )

    def test_a_provenance_record_without_a_key_is_refused(self):
        record = {k: v for k, v in RECORD.items() if k != "config_hash"}
        with pytest.raises(errors.InputError, match="config_hash"):
            self.build(record=record)
        stored = self.build().encode()
        del stored["provenance"]["run"]
        with pytest.raises(errors.InputError, match="run"):
            model_card.Card.decode(stored)

    def test_the_card_round_trips_through_json(self, lineup):
        card = self.build(self.conduct())
        record = json.loads(json.dumps(card.encode()))
        assert record[records.KEY] == 3
        assert record["review"] == "machine_generated_unreviewed"
        assert list(record["sections"]) == list(findings.MEASURED)
        assert model_card.Card.decode(record) == card

    def test_the_card_is_read_from_a_file(self, lineup, tmp_path):
        card = self.build(self.conduct())
        path = tmp_path / "model_card.json"
        path.write_text(json.dumps(card.encode()))
        assert model_card.Card.read(path) == card
        path.write_text("[]")
        with pytest.raises(errors.InputError, match="JSON object"):
            model_card.Card.read(path)

    @pytest.mark.parametrize("stored", [1, 2])
    def test_an_older_card_is_refused_not_migrated(self, stored):
        record = self.build().encode()
        record[records.KEY] = stored
        with pytest.raises(errors.InputError, match="version"):
            model_card.Card.decode(record)

    def test_a_card_without_a_version_or_a_key_is_refused(self):
        record = self.build().encode()
        unversioned = {k: v for k, v in record.items() if k != records.KEY}
        with pytest.raises(errors.InputError, match="only version 3"):
            model_card.Card.decode(unversioned)
        del record["coverage"]
        with pytest.raises(errors.InputError, match="coverage"):
            model_card.Card.decode(record)

    def test_a_card_with_other_sections_is_refused(self):
        record = self.build().encode()
        record["sections"] = {"performance": []}
        with pytest.raises(errors.InputError, match="holds the sections"):
            model_card.Card.decode(record)
