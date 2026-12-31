"""The configured AIF360 mitigation is judged with CM13 and logged."""

import json
import math

import numpy
import pandas
import pytest
import support

from scmle.contracts import tasks
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import settings

# Validation folds of the powered run. Derivation: the remedy stage judges
# the mitigation on the last development fold's held-out rows, so two
# folds hold out half the development rows, the most any fold split does.
FOLDS = 2
# Share of rows the remedy stage judges on: the development share (1 minus
# the default locked test share, 0.20) over `FOLDS`.
JUDGED = (1 - 0.20) / FOLDS
# Groups in the fixture, drawn with even odds.
GROUPS = 2
# Largest per-row variance of a selection rate, p(1 - p) at p = 0.5, for
# each of the two groups compared.
VARIANCE = 2 * 0.25


MITIGATION = "RejectOptionClassification"
SPEC = tasks.Fairness(sensitive=["group"], mitigation=MITIGATION)


class TestFairnessMitigation:
    """The fairness mitigation tests."""

    @staticmethod
    def powered():
        """Rows the fixture needs for CM12 to pass with power 0.80.

        RejectOptionClassification searches for an |SPD| within its band on
        the development rows, so the mitigated gap may sit at the band. CM12
        passes only when the gap's interval lies wholly under `parity`, so
        each group needs the C19 size for a gap of `parity` minus the band at
        power `POWER` (`dataset.Power`), at the largest rate variance; the
        judged fold holds `JUDGED` of the rows, split over `GROUPS` groups.

        Returns:
            The number of rows to draw.
        """
        rule = dataset.Power(
            alpha=0.05,
            power=settings.POWER,
            effect=settings.PARITY - mitigation.Rejection.band,
        )
        return math.ceil(GROUPS * rule.size(VARIANCE) / JUDGED)

    @staticmethod
    def biased(rows=3000, seed=0, shift=1.0):
        rng = numpy.random.default_rng(seed)
        group = rng.choice(["a", "b"], rows)
        skill = rng.normal(size=rows)
        score = skill + numpy.where(group == "b", -shift, 0.0)
        data = pandas.DataFrame(
            {
                "group": group,
                "skill": skill + numpy.where(group == "b", -shift, 0.0),
                "noise": rng.normal(size=rows),
            }
        )
        data["y"] = (score + rng.normal(0, 0.8, rows) > 0).astype(int)
        return data

    @staticmethod
    def run(tmp_path, data, **kwargs):
        kwargs.setdefault("fairness", tasks.Fairness(sensitive=["group"]))
        return support.make_project(
            data,
            "y",
            budget=300,
            directory=tmp_path,
            models=tasks.Candidates(families=["linear"]),
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def mitigated(self, tmp_path_factory):
        return self.run(
            tmp_path_factory.mktemp("fair"),
            self.biased(self.powered()),
            fairness=SPEC,
            folds=FOLDS,
        )

    def test_the_mitigation_and_its_cost_check_are_recorded(self, mitigated):
        record = mitigated.evaluation["mitigation"]

        assert record["mitigation"] == MITIGATION
        assert record["probe"] == "mitigation_rejection"
        assert record["verdict"]["ids"] == ["CM12"]
        assert record["harm"]["ids"] == ["CM13"]

    def test_the_powered_mitigation_closes_the_gap(self, mitigated):
        found = mitigated.evaluation["mitigation"]["verdict"]

        assert found["status"] == "pass", found["reason"]
        assert found["statistic"] < found["detail"]["before"]

    def test_the_cost_check_reaches_a_verdict(self, mitigated):
        price = mitigated.evaluation["mitigation"]["harm"]

        assert price["status"] in {"pass", "fail"}, price["reason"]
        assert price["statistic"] > 0

    def test_the_decision_is_logged_with_both_verdicts(self, mitigated):
        log = json.loads(
            (mitigated.directory / "diagnostics/decision_log.json").read_text()
        )
        label = f"fairness:{MITIGATION}"

        entries = [o for o in log["outcomes"] if o["technique"] == label]

        assert entries
        assert "mitigation cost (CM13)" in entries[0]["reason"]

    def test_an_unknown_mitigation_is_refused_with_the_valid_names(
        self, tmp_path
    ):
        spec = tasks.Fairness(sensitive=["group"], mitigation="Thresholds")

        with pytest.raises(ValueError, match="RejectOptionClassification"):
            self.run(tmp_path, self.biased(400), fairness=spec)

    def test_mitigation_needs_a_sensitive_column(self, tmp_path):
        with pytest.raises(ValueError, match=r"fairness\.sensitive\b"):
            support.make_project(
                self.biased(200),
                "y",
                directory=tmp_path,
                fairness={"mitigation": MITIGATION},
            )

    def test_nothing_is_changed_unless_asked(self, tmp_path):
        result = self.run(tmp_path, self.biased())

        assert result.evaluation["mitigation"] is None
