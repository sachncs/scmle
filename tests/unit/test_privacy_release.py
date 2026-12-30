"""Tests for the released-table checks: k-anonymity and l-diversity (G21)
and distance to the closest record (G19).

k and l are exact: a planted unique or homogeneous class must fail and a
generalised table must pass. A release of verbatim training rows must
fail the closest-record share and fresh draws must pass it.
"""

import itertools

import numpy
import pandas
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import release
from tests import planted


class TestAnonymity:
    def table(self, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "age": rng.choice([20, 30, 40, 50], 200),
                "sex": rng.choice(["f", "m"], 200),
                "disease": rng.choice(["a", "b", "c"], 200),
            }
        )

    def inputs(self):
        return planted.Planted.binary().inputs()

    def test_planted_unique_row_fails(self):
        table = self.table()
        table.loc[len(table)] = {"age": 97, "sex": "f", "disease": "a"}
        probe = release.Anonymity(table, quasi=("age", "sex"))
        found = verdict.Verdict.decode(probe.compute(self.inputs()))
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 1.0
        assert found.detail["risk"] == 1.0

    def test_generalised_table_passes(self):
        for seed in range(3):
            probe = release.Anonymity(self.table(seed), quasi=("age", "sex"))
            assert probe.compute(self.inputs())["status"] == "pass", seed

    def test_no_table_or_quasi_identifiers_is_unassessable(self):
        assert release.Anonymity().compute(self.inputs())["status"] == (
            "unassessable"
        )
        missing = release.Anonymity(self.table(), quasi=("zip",))
        assert missing.compute(self.inputs())["status"] == "unassessable"

    def test_planted_homogeneous_class_fails_diversity(self):
        table = self.table()
        table.loc[table.age == 20, "disease"] = "a"
        probe = release.Diversity(table, quasi=("age",), attribute="disease")
        found = verdict.Verdict.decode(probe.compute(self.inputs()))
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 1.0
        assert found.detail["entropy"] == pytest.approx(1.0)

    def test_diverse_classes_pass(self):
        probe = release.Diversity(
            self.table(), quasi=("age", "sex"), attribute="disease"
        )
        found = verdict.Verdict.decode(probe.compute(self.inputs()))
        assert found.status is verdict.Status.PASS
        assert 0.0 <= found.detail["closeness"] < 0.5

    def test_diversity_without_sensitive_column_is_unassessable(self):
        probe = release.Diversity(self.table(), quasi=("age",))
        assert probe.compute(self.inputs())["status"] == "unassessable"


class TestDistance:
    def test_planted_verbatim_copies_fail(self):
        problem = planted.Planted.binary()
        copies = problem.reference.sample(200, random_state=0)
        probe = release.Distance(copies)
        found = verdict.Verdict.decode(probe.compute(problem.inputs()))
        assert found.status is verdict.Status.FAIL
        assert found.low > release.Distance.closer

    def test_fresh_draws_pass(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed)
            fresh = planted.Draw(seed + 100, 200).frame
            report = release.Distance(fresh).compute(problem.inputs())
            assert report["status"] == "pass", seed
            assert "never sufficient alone" in report["detail"]["caveat"]

    def test_without_table_or_rows_is_unassessable(self):
        problem = planted.Planted.binary()
        assert release.Distance().compute(problem.inputs())["status"] == (
            "unassessable"
        )
        probe = release.Distance(problem.reference)
        inputs = problem.inputs(reference=None)
        assert probe.compute(inputs)["status"] == "unassessable"

    def test_passed_deadline_is_skipped(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        problem = planted.Planted.binary()
        report = release.Distance(problem.reference).compute(
            problem.inputs(deadline=-1.0)
        )
        assert report["status"] == "skipped"
