"""The C16 evidence module runs at smoke size and matches its registration.

docs/preregistration/c16.md. These tests draw the development stream
`equity.development` only, at one seed per arm, and decide nothing: a
Clopper-Pearson row cannot pass on fewer than `detect`'s minimum seeds.
"""

import importlib
import json
import pathlib
import re

import numpy
import pytest

from benchmarks import acceptance
from benchmarks.evidence.equity import design
from benchmarks.evidence.equity import plants
from benchmarks.evidence.equity import runner
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.holistic import probe

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRATION = ROOT / "docs" / "preregistration" / "c16.md"
LABELS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9")
LABELS += ("E1", "E2", "E3", "M1", "M2")
# A sample-size row: variable | rule | true rate | alpha | minimum | planned.
TABLE = re.compile(
    r"^\| `(\w+)` \| (floor|ceiling) \| ([\d.]+) \| ([\d.]+) \| (\d+) \| "
    r"(\d+) \|$",
    re.MULTILINE,
)
# A cheap cross-section of every kind of row, run at one seed.
SMOKE = ("D1", "D3", "D9", "E1", "E2", "M2")


class TestPlan:
    """The registered variables and rows."""

    @pytest.fixture(scope="class")
    def settings(self) -> design.Settings:
        return design.Settings.load()

    def test_settings_follow_acceptance(self, settings):
        variables = acceptance.load()
        assert settings.selection == variables["C16_selection"].value == 0.20
        assert settings.rows == 3000 and settings.cells == 6000
        assert settings.seeds == variables["seeds"].value == 200
        assert settings.cost == 0.10 and settings.sparse == 40

    def test_the_plan_lists_every_registered_row(self, settings):
        rows = design.Plan(settings=settings).rows()
        assert tuple(row.label for row in rows) == LABELS
        text = REGISTRATION.read_text(encoding="utf-8")
        assert all(f"| {row.label} |" in text for row in rows[:9])
        assert all(row.label in text for row in rows[9:])

    def test_the_sample_size_table_recomputes(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        variables = acceptance.load()
        power = variables["power"].value
        rows = TABLE.findall(text)
        assert len(rows) == 4
        for name, kind, truth, alpha, least, planned in rows:
            bound = (
                acceptance.ceiling if kind == "ceiling" else acceptance.floor
            )
            rule = bound(name, variables)
            assert rule.minimum(float(alpha)) == int(least)
            found = rule.plan(float(truth), float(alpha), power)
            assert found == int(planned)
        assert "[c16.md](c16.md)" in (
            REGISTRATION.parent / "README.md"
        ).read_text(encoding="utf-8")

    def test_unknown_rows_are_refused(self):
        stream = streams.Stream.development(runner.MODULE)
        with pytest.raises(ValueError, match="no C16 row"):
            runner.Run(stream=stream, seeds=1, labels=("Z9",)).execute()


class TestSmoke:
    """One development seed of a cross-section of the rows."""

    @pytest.fixture(scope="class")
    def document(self) -> dict[str, object]:
        stream = streams.Stream.development(runner.MODULE)
        return runner.Run(stream=stream, seeds=1, labels=SMOKE).execute()

    def test_smoke_runs_every_kind_of_row_on_the_development_stream(
        self, document
    ):
        assert document["stream"] == "equity.development"
        assert document["registered"] is False and document["passed"] is False
        found = {row["label"]: row for row in document["rows"]}
        assert set(found) == set(SMOKE)
        assert {row["kind"] for row in found.values()} == {
            "detection",
            "exclusion",
            "comparison",
        }
        # Failures come first.
        passed = [row["passed"] for row in document["rows"]]
        assert passed == sorted(passed)
        assert document["failed"] == [
            r["label"] for r in document["rows"] if not r["passed"]
        ]
        json.dumps(document)

    def test_one_seed_cannot_pass_a_clopper_pearson_row(self, document):
        found = {row["label"]: row for row in document["rows"]}
        for label in ("D1", "D3", "D9"):
            assert found[label]["passed"] is False
            assert found[label]["planted"]["seeds"] == 1

    def test_the_comparison_keeps_every_seed(self, document):
        found = {row["label"]: row for row in document["rows"]}["M2"]
        assert found["mitigation"] == "Equalized"
        assert len(found["reductions"]) == len(found["drops"]) == 1
        assert found["pvalue"] is None and found["bound"] is None


class TestPlants:
    """The planted families, the spoiler and the CM13 wrapper."""

    def test_withheld_twin_withholds_nothing(self):
        planted = plants.Withheld(effect=0.2, rows=300)
        twin = planted.twin().build(7)
        assert twin.estimator.share == 0.0
        assert not twin.estimator.withheld(twin.features).any()
        assert planted.build(7).estimator.share == pytest.approx(
            0.2 / plants.TPR
        )
        assert pytest.approx(0.8524, abs=1e-4) == plants.TPR

    def test_crossed_problems_declare_both_columns(self):
        problem = plants.Crossed(effect=0.2, rows=200).build(3)
        assert problem.inputs().sensitive == plants.CROSSED

    def test_sparse_family_keeps_a_small_group(self):
        member = plants.Sparse(effect=40 / 3000, rows=3000)
        assert member.twin().level == 0.5
        problem = member.build(11)
        assert problem.features.group.sum() < 100

    def test_lopsided_twin_is_the_fitted_model(self):
        problem = plants.Lopsided(effect=2.0, rows=200).twin().build(5)
        base = problem.estimator.fitted.predict_proba(problem.features)
        assert numpy.allclose(
            problem.estimator.predict_proba(problem.features), base
        )

    def test_spoiler_turns_only_group_zero_negatives(self):
        problem = families.Biased(effect=0.2, rows=300).twin().build(9)
        inputs = problem.inputs()
        split = mitigation.Split.read(inputs)
        before = mitigation.Outcome.predict(
            inputs.estimator, inputs.features, inputs.positive
        )
        after = plants.Spoiler(share=1.0).mitigate(inputs, split)
        changed = after.labels != before.labels
        assert changed.any()
        assert (inputs.features.group.to_numpy()[changed] == 0).all()
        assert after.labels[changed].all()
        unchanged = plants.Spoiler(share=0.0).mitigate(inputs, split)
        assert (unchanged.labels == before.labels).all()

    def test_evidence_classes_register_no_catalogue_id(self):
        listed = {
            member
            for members in probe.Probe.registry.values()
            for member in members
        }
        assert plants.Checked not in listed and plants.Spoiler not in listed


class TestStatistics:
    """The paired statistics of the comparative rows."""

    def test_paired_statistics(self):
        assert design.Paired(values=(0.1,)).pvalue() is None
        assert design.Paired(values=(0.0, 0.0)).pvalue() == 1.0
        assert design.Paired(values=(0.1, 0.2, 0.3, 0.2, 0.1)).pvalue() < 0.05
        bound = design.Paired(values=(0.02, 0.03, 0.04)).upper(0.05)
        assert bound == pytest.approx(0.03 + 2.919986 * 0.01 / 3**0.5, rel=1e-5)


class TestCommand:
    """The command line."""

    def test_validation_needs_the_registered_write(self, capsys):
        entry = importlib.import_module("benchmarks.evidence.equity.__main__")
        assert entry.Command().main(["--smoke", "--validation"]) == 2
        assert "validation" not in capsys.readouterr().out
