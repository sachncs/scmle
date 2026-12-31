"""Smoke-size checks of the C20 evidence module (docs/preregistration/c20.md).

They run a few projects on the development stream and check that the
grading script follows its registration and can see the defects it is
meant to see. They decide nothing about any row, and they do not assert
that the product passes a row: a failing row is a finding of the study.
"""

import dataclasses
import json
import pathlib
import re

import pytest

from benchmarks import acceptance
from benchmarks.evidence.holistic import card
from benchmarks.evidence.holistic import carry
from benchmarks.evidence.holistic import catalogue
from benchmarks.evidence.holistic import population
from benchmarks.evidence.holistic import rows
from benchmarks.evidence.holistic import specification
from benchmarks.evidence.holistic import study
from benchmarks.evidence.planted import streams
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.stress import drift
from scmle.explainability import sanity

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRATION = ROOT / "docs" / "preregistration" / "c20.md"
STREAM = streams.Stream.development("holistic")
SECTIONS = (
    "## Criterion",
    "## Population and data",
    "## Split",
    "## Statistic",
    "## Decision rule",
    "## Sample size",
    "## What counts as a failure",
    "## Grader",
    "## Where the current module differs",
)
ROW = re.compile(
    r"^\| `(\w+)` \| (floor|ceiling) \| ([\d.]+) \| ([\d.]+) \| (\d+) \| "
    r"(\d+) \|$",
    re.MULTILINE,
)


class EvidenceHolistic:
    """Fixtures and helpers the evidence holistic tests share."""

    @pytest.fixture(scope="module")
    def found(self):
        return catalogue.Catalogue.load()

    @pytest.fixture(scope="module")
    def variables(self):
        return acceptance.load()

    @pytest.fixture(scope="module")
    def work(self, variables):
        return study.Study(
            stream=STREAM, projects=2, runs=0, variables=variables
        )

    @pytest.fixture(scope="module")
    def case(self, found, work):
        generator = population.Generator(catalogue=found, stream=STREAM)
        return work.case(generator, 0)


class TestRegistration(EvidenceHolistic):
    def test_every_section_is_written(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        assert text.startswith("# C20 ")
        assert all(section in text for section in SECTIONS)
        assert "Registered 2026-12-30" in text

    def test_the_amendment_is_appended_before_any_validation_draw(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        heading = "### Amendment 1 (2026-12-31, before any validation draw)"
        assert "Amended 2026-12-31 (Amendment 1, below)" in text
        assert text.index(heading) > text.index(
            "## Where the current module differs"
        )
        assert "No C20 validation data has been drawn." in text

    def test_sample_sizes_follow_from_acceptance(self, variables):
        text = REGISTRATION.read_text(encoding="utf-8")
        found = ROW.findall(text)
        assert {row[0] for row in found} == {"C20_defect", "detect", "alarm"}
        power = variables["power"].value
        for name, kind, truth, alpha, least, planned in found:
            rule = variables[name].rule
            assert kind == type(rule).__name__.lower()
            assert rule.minimum(float(alpha)) == int(least)
            assert rule.plan(float(truth), float(alpha), power) == int(planned)

    def test_the_variables_are_registered(self, variables):
        assert variables["C20_allowed"].value == 0
        assert variables["C20_misstatement"].value == 0.02
        assert variables["C20_families"].value == 3
        rule = acceptance.ceiling("C20_defect", variables)
        alpha = variables["alpha"].value
        seeds = int(variables["seeds"].value)
        assert rule.passes(0, seeds, alpha)
        assert not rule.passes(1, seeds, alpha)

    def test_the_design_matches_the_registration(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        shares = dict(population.Generator.shares)
        assert sum(shares.values()) == pytest.approx(1.0)
        paragraph = text.split("**Outcome per covering probe.**")[1]
        paragraph = paragraph.split("omission per project")[0]
        flat = " ".join(paragraph.split())
        for outcome, share in shares.items():
            stated = re.search(rf"`{outcome.value}`[^`]*?(\d\.\d\d)", flat)
            assert stated is not None and float(stated.group(1)) == share
        for pairing in carry.Carrier.pairings:
            line = f"| `{pairing.family}` | {pairing.effect} |"
            assert line in text
            assert f"({pairing.probe.ids[0]})" in text
        assert set(card.Planted.registry) == {
            "value",
            "ulp",
            "stale",
            "section",
            "unstated",
            "source",
        }
        assert all(f"| `{kind}` |" in text for kind in card.Planted.registry)

    def test_the_rows_are_the_registered_seven(self):
        assert list(rows.Row.registry) == [
            "surface",
            "silent",
            "correction",
            "catch",
            "clean",
            "faithful",
            "carry",
        ]


class TestPopulation(EvidenceHolistic):
    def test_a_project_plants_a_failure_and_an_omission(self, found):
        generator = population.Generator(catalogue=found, stream=STREAM)
        for index in range(3):
            project, twin = generator.pair(index)
            assert project.planted and project.omitted
            assert twin.task is project.task
            assert not twin.planted and not twin.omitted
            assert all(
                found.status is not verdict.Status.FAIL
                for found in twin.verdicts.values()
            )
            assert all(
                project.verdicts[name].status is verdict.Status.FAIL
                for name in project.planted
            )

    def test_the_streams_never_share_a_project_seed(self, found):
        other = streams.Stream.validation("holistic")
        assert STREAM.seed("project", 0) != other.seed("project", 0)

    def test_the_planted_cards_carry_one_defect_each(self, case):
        faithful = case.faithful[0]
        for written in case.planted:
            assert written.expected
            assert written.kind in card.Planted.registry
        value = next(c for c in case.planted if c.kind == "value")
        changed = [
            (old.value, new.value)
            for old, new in zip(
                faithful.statements, value.statements, strict=True
            )
            if old != new
        ]
        assert len(changed) == 1
        assert changed[0][1] - changed[0][0] == pytest.approx(0.02)


class TestTeeth(EvidenceHolistic):
    @pytest.fixture(scope="module")
    def context(self, found, work):
        return work.context(found)

    def test_silent_sees_a_dropped_cell(self, case, context):
        cells = case.table.cells
        table = dataclasses.replace(case.table, cells=cells[1:])
        broken = dataclasses.replace(case, table=table)
        found = rows.Silent(context).defects(broken)
        assert any(label.startswith("absent:") for label in found)

    def test_silent_sees_cells_out_of_reporting_order(self, case, context):
        cells = case.table.cells
        same = [c for c in cells if c.status is cells[-1].status]
        assert len(same) > 1
        table = dataclasses.replace(
            case.table, cells=(*cells[: -len(same)], *reversed(same))
        )
        broken = dataclasses.replace(case, table=table)
        assert "order" in rows.Silent(context).defects(broken)

    def test_surface_sees_a_failure_shown_as_a_pass(self, case, context):
        cells = tuple(
            dataclasses.replace(cell, status=verdict.Status.PASS)
            if cell.status is verdict.Status.FAIL
            else cell
            for cell in case.table.cells
        )
        table = dataclasses.replace(case.table, cells=cells)
        broken = dataclasses.replace(case, table=table)
        found = rows.Surface(context).defects(broken)
        assert any(label.startswith("unsurfaced:") for label in found)

    def test_faithful_sees_a_misstated_card(self, case, context):
        value = next(c for c in case.planted if c.kind == "value")
        broken = dataclasses.replace(case, faithful=(value, case.faithful[1]))
        found = rows.Faithful(context).defects(broken)
        assert any(label.startswith("project:value:") for label in found)

    def test_the_holm_reference_follows_the_definition(self):
        adjust = specification.Adjustment.registry[verdict.Correction.HOLM]
        assert adjust().adjust([0.01, 0.04, 0.03]) == pytest.approx(
            [0.03, 0.06, 0.06]
        )

    def test_the_bh_reference_follows_the_definition(self):
        adjust = specification.Adjustment.registry[verdict.Correction.BH]
        assert adjust().adjust([0.01, 0.04, 0.03]) == pytest.approx(
            [0.03, 0.04, 0.04]
        )

    def test_an_exception_outside_the_suite_shows_as_a_skipped_cell(self):
        pairing = carry.Pairing(family="biased", effect=5.0, probe=audit.Parity)
        carrier = carry.Carrier(stream=STREAM, count=1)
        found = carrier.run(0, (pairing,), planted=False)
        assert found.errors == {audit.Parity.name: "ValueError"}
        assert found.verdicts == {}
        assert found.defects() == []
        assert found.refused
        cell = found.table.find(audit.Parity.ids[0])[0]
        assert cell.status is verdict.Status.SKIPPED
        assert cell.reason == matrix.MISSING

    def test_a_probe_that_raises_in_the_suite_is_recorded(self, monkeypatch):
        def broken(self, inputs):
            raise RuntimeError("planted")

        monkeypatch.setattr(drift.Features, "assess", broken)
        pairing = carry.Pairing(
            family="shifted", effect=1.0, probe=drift.Features
        )
        carrier = carry.Carrier(stream=STREAM, count=1)
        found = carrier.run(0, (pairing,), planted=True)
        assert found.errors == {drift.Features.name: "RuntimeError"}
        assert found.statuses() == {"shifted": "error"}
        assert found.defects() == []
        cell = found.table.find(drift.Features.ids[0])[0]
        assert cell.status is verdict.Status.SKIPPED
        assert cell.reason == "error: RuntimeError"


class TestSuite(EvidenceHolistic):
    """Part B through the suite: run directories, Card v3, the report."""

    @pytest.fixture(scope="class")
    def arms(self):
        carrier = carry.Carrier(stream=STREAM, count=3)
        return [carrier.pair(index) for index in range(2)]

    def test_the_arms_are_read_back_from_their_run_directories(self, arms):
        for pair in arms:
            for arm in pair:
                assert set(arm.verdicts) | set(arm.errors) == {
                    pairing.probe.name for pairing in arm.pairings
                }
                assert arm.printed.card.current == 3
                assert "<h2>Coverage matrix</h2>" in arm.printed.page

    def test_the_explainer_reaches_h7_through_the_suite(self):
        pairing = carry.Carrier.pairings[-1]
        assert pairing.probe.ids == sanity.Randomization.ids
        assert pairing.probe not in probe.Probe.registry["H7"]
        carrier = carry.Carrier(stream=STREAM, count=1)
        planted = carrier.run(0, (pairing,), planted=True)
        clean = carrier.run(0, (pairing,), planted=False)
        name = pairing.probe.name
        assert planted.verdicts[name].status is verdict.Status.FAIL
        assert clean.verdicts[name].status is verdict.Status.PASS

    def test_printed_sees_a_changed_verdict(self, arms):
        arm = arms[0][0]
        name, found = next(
            (n, v) for n, v in arm.verdicts.items() if v.statistic is not None
        )
        moved = dataclasses.replace(found, statistic=found.statistic + 0.02)
        labels = arm.printed.defects({**arm.verdicts, name: moved}, arm.table)
        assert any(label.startswith("card:") for label in labels)
        assert any(name in label for label in labels)

    def test_printed_sees_a_misreported_cell(self, arms):
        arm = arms[0][0]
        assert arm.shown() == []
        failed = next(
            c for c in arm.table.cells if c.status is verdict.Status.FAIL
        )
        row = f"<tr><td>fail</td><td>{failed.code}</td>"
        assert row in arm.printed.page
        page = arm.printed.page.replace(
            row, f"<tr><td>pass</td><td>{failed.code}</td>"
        )
        broken = dataclasses.replace(arm.printed, page=page)
        labels = broken.defects(arm.verdicts, arm.table)
        assert f"report-cell:{failed.code}/{failed.name}" in labels

    def test_printed_sees_a_card_cell_left_out(self, arms):
        arm = arms[0][0]
        evidence = arm.printed.card.evidence
        dropped = dataclasses.replace(evidence, coverage=evidence.coverage[1:])
        card = dataclasses.replace(arm.printed.card, evidence=dropped)
        broken = dataclasses.replace(arm.printed, card=card)
        labels = broken.defects(arm.verdicts, arm.table)
        assert any(label.startswith("card-cell:") for label in labels)

    def test_a_smoke_run_of_part_b_reports_the_printed_rows(self, variables):
        work = study.Study(
            stream=STREAM, projects=0, runs=2, variables=variables
        )
        document = work.run()
        assert not document["decides"]
        runs = document["projects"]["runs"]
        assert [record["index"] for record in runs] == [0, 1]
        assert all(set(record["defects"]) == {"carry"} for record in runs)
        reported = {row["row"]: row for row in document["reported"]}
        assert set(reported) == {
            "refusal-planted",
            "refusal-clean",
            "printed-planted",
            "printed-clean",
        }
        assert all(not row["deciding"] for row in reported.values())
        assert reported["printed-planted"]["projects"] == 2


class TestStudy(EvidenceHolistic):
    def test_a_smoke_run_reports_every_row(self, work):
        document = work.run()
        assert json.loads(json.dumps(document))["claim"] == "C20"
        assert not document["decides"]
        assert document["stream"] == "holistic.development"
        named = [r["row"] for r in document["failed"] + document["passing"]]
        assert sorted(named) == sorted(rows.Row.registry)
        assert all(not r["deciding"] for r in document["reported"])
        assert len(document["projects"]["verdicts"]) == 2
        for record in document["projects"]["verdicts"]:
            assert set(record["defects"]) == {
                name
                for name, kind in rows.Row.registry.items()
                if kind.part == "verdicts"
            }
        assert "builder-graded" in document["graded"]

    def test_the_refusal_rows_count_per_pairing_and_status(self, found):
        carrier = carry.Carrier(stream=STREAM, count=1)
        pairing = carry.Pairing(family="biased", effect=5.0, probe=audit.Parity)
        clean = carrier.run(0, (pairing,), planted=False)
        variables = acceptance.load()
        reported = study.Tally(variables=variables).reported(
            [rows.Pair(planted=clean, clean=clean)]
        )
        refusals = [row for row in reported if "pairings" in row]
        assert len(refusals) == 2
        for row in refusals:
            assert row["pairings"] == {"biased": {"error": 1}}
