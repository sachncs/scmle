"""The dataset card (N3) and REFORMS (N4) checklists of a run.

`documentation.Survey` answers them from what the run recorded,
`model_card.Reporting` checks them, lays their cells into the matrix and
states them on the card, and the run report gives each a line. An item
nobody answered must read missing, never filled.
"""

import dataclasses
import json
import types

import pytest

from scmle.artifacts import report
from scmle.contracts import data
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.governance import model_card
from scmle.pipeline.stages import documentation
from tests.unit.test_model_card import ModelCard
from tests.unit.test_model_card import RECORD


class Kit:
    """Builds what a run records: manifest, profile, verdicts, survey."""

    @staticmethod
    def manifest(**source):
        return data.Manifest(
            identifier="ds_1",
            digests={"data": "sha256:d", "schema": "sha256:s"},
            rows=120,
            columns=4,
            target="churn",
            snapshot="snap_1",
            source=data.Origin(acquisition="local-file", **source),
        )

    @staticmethod
    def profile():
        plan = types.SimpleNamespace(
            numeric=("age",),
            categorical=("plan",),
            text=(),
            dropped={"id": "key"},
        )
        return types.SimpleNamespace(
            plan=plan, quality=("q",), risks=(), leakage={}
        )

    @staticmethod
    def found(code, axis, status=verdict.Status.PASS):
        return verdict.Verdict(
            status=status,
            ids=(code,),
            axis=axis,
            cost=verdict.Cost.CHEAP,
            reason="" if status.available else "nothing to read",
        )

    @classmethod
    def survey(cls, verdicts=None, **source):
        return documentation.Survey(
            manifest=cls.manifest(**source),
            profile=cls.profile(),
            model="ridge",
            metric="roc_auc",
            provenance=RECORD,
            seed=7,
            verdicts=verdicts or {},
        )


class TestSurvey:
    def test_undeclared_metadata_reads_missing_not_filled(self):
        checked = model_card.Reporting.answer(
            Kit.survey().datasheet(), Kit.survey().reforms()
        )
        sheet = checked.datasheet.block
        assert sheet.missing == (
            "motivation",
            "collection",
            "uses",
            "distribution",
            "maintenance",
            "pii",
        )
        assert sheet.answered == ("composition", "preprocessing")
        assert sheet.outcome.status is verdict.Status.FAIL
        assert sheet.outcome.statistic == 6.0
        assert set(checked.datasheet.answers) == set(sheet.answered)
        reforms = checked.reforms.block
        assert reforms.missing == (
            "goals",
            "leakage",
            "metrics",
            "generalization",
        )
        assert reforms.outcome.ids == ("N4",)

    def test_the_reader_acquisition_alone_does_not_answer_collection(self):
        assert Kit.survey().datasheet()["collection"] is None
        filled = Kit.survey(sampling="2024 customers").datasheet()["collection"]
        assert filled == "sampling: 2024 customers; acquisition: local-file"

    def test_declared_metadata_answers_its_items(self):
        answers = Kit.survey(
            sampling="2024 customers", license="CC-BY-4.0", owner="data team"
        )
        sheet = answers.datasheet()
        assert sheet["distribution"] == "license: CC-BY-4.0"
        assert sheet["maintenance"] == "owner: data team"
        assert answers.reforms()["goals"] == (
            "target churn on the population 2024 customers"
        )

    def test_a_measured_verdict_answers_and_an_unassessed_one_does_not(self):
        measured = Kit.survey(
            {
                "pii_scan": Kit.found("G20", verdict.Axis.PRIVACY),
                "heldout": Kit.found("A1", verdict.Axis.CORRECTNESS),
                "contamination": Kit.found("K5", verdict.Axis.DATA),
                "shift_test": Kit.found("I1", verdict.Axis.SHIFT),
            }
        )
        assert measured.datasheet()["pii"] == "pii_scan (G20): pass"
        answers = measured.reforms()
        assert answers["metrics"] == "heldout (A1): pass"
        assert answers["leakage"] == "contamination (K5): pass"
        assert (
            answers["generalization"] == "1 shift and slice verdicts measured"
        )
        unassessed = Kit.survey(
            {
                "pii_scan": Kit.found(
                    "G20", verdict.Axis.PRIVACY, verdict.Status.UNASSESSABLE
                ),
                "heldout": Kit.found(
                    "A1", verdict.Axis.CORRECTNESS, verdict.Status.SKIPPED
                ),
            }
        )
        assert unassessed.datasheet()["pii"] is None
        assert unassessed.reforms()["metrics"] is None

    def test_a_metric_interval_without_a_floor_answers_metrics(self):
        # Without `assurance.gates.floor`, A1 is unassessable but stores
        # the metric and its bootstrap interval: the interval was measured.
        reported = dataclasses.replace(
            Kit.found(
                "A1", verdict.Axis.CORRECTNESS, verdict.Status.UNASSESSABLE
            ),
            statistic=0.81,
            low=0.76,
            high=0.86,
        )
        answers = Kit.survey({"heldout": reported}).reforms()
        assert answers["metrics"] == "heldout (A1): unassessable"
        checked = model_card.Reporting.answer(
            Kit.survey().datasheet(),
            Kit.survey({"heldout": reported}).reforms(),
        )
        assert "metrics" not in checked.reforms.block.missing

    def test_reproducibility_needs_the_provenance_digests(self):
        assert "seed 7" in Kit.survey().reforms()["reproducibility"]
        bare = dataclasses.replace(Kit.survey(), provenance={"run_id": "r"})
        assert bare.reforms()["reproducibility"] is None


class ReportingChecklists:
    """Fixtures and helpers the reporting checklists tests share."""

    @pytest.fixture
    def lineup(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        ModelCard.define("heldout", ("A1",), verdict.Axis.CORRECTNESS)


class TestReporting(ReportingChecklists):
    def test_lay_adds_two_cells_that_are_not_required(self, lineup):
        assessed = ModelCard.conduct()
        checked = model_card.Reporting.answer(
            Kit.survey().datasheet(), Kit.survey().reforms()
        )
        laid = checked.lay(assessed)
        (sheet,) = laid.table.find("N3")
        (reforms,) = laid.table.find("N4")
        assert (sheet.name, reforms.name) == ("datasheet", "reforms")
        assert sheet.status is verdict.Status.FAIL
        assert not sheet.required
        assert not reforms.required
        assert laid.verdicts == assessed.verdicts
        assert laid.review == assessed.review
        assert laid.decision.blocked == assessed.decision.blocked

    def test_the_card_lists_the_cells_and_round_trips(self, lineup):
        checked = model_card.Reporting.answer(
            Kit.survey().datasheet(), Kit.survey().reforms()
        )
        card = dataclasses.replace(
            ModelCard.build(checked.lay(ModelCard.conduct())), reporting=checked
        )
        codes = {row.code for row in card.evidence.coverage}
        assert {"N3", "N4"} <= codes
        stored = json.loads(json.dumps(card.encode()))
        assert stored["reporting"]["datasheet"]["block"]["missing"][0] == (
            "motivation"
        )
        assert model_card.Card.decode(stored) == card


class TestReportLine(ReportingChecklists):
    def test_each_checklist_names_its_missing_items(self, lineup):
        checked = model_card.Reporting.answer(
            Kit.survey().datasheet(), Kit.survey().reforms()
        )
        layout = checked.lay(ModelCard.conduct()).encode()
        result = types.SimpleNamespace(assessment=layout)
        text = report.Renderer.reporting(result)
        assert (
            "<p>Dataset card (N3): <b>fail</b>; 2 answered, missing: "
            "motivation, collection, uses, distribution, maintenance, pii</p>"
        ) in text
        assert "<p>REFORMS (N4): <b>fail</b>; 4 answered, missing: " in text

    def test_without_a_cell_the_checklist_reads_not_checked(self):
        text = report.Renderer.reporting(types.SimpleNamespace(assessment=None))
        assert text == (
            "<p>Dataset card (N3): not checked in this run</p>"
            "<p>REFORMS (N4): not checked in this run</p>"
        )
