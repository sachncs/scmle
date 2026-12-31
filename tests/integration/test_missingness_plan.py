"""Missing-value flags are planned only when gaps carry signal."""

import json

import numpy
import pandas
import support

from scmle.contracts import tasks


class TestMissingnessPlan:
    """The missingness plan tests."""

    @staticmethod
    def frame(informative, rows=1500, seed=0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"x": rng.normal(size=rows), "gappy": rng.normal(size=rows)}
        )
        data["y"] = (data.x + rng.normal(0, 1.0, rows) > 0).astype(int)
        if informative:
            gaps = (data.y == 1) & (rng.random(rows) < 0.6)
        else:
            gaps = rng.random(rows) < 0.25
        data.loc[gaps, "gappy"] = numpy.nan
        return data

    @staticmethod
    def run(informative, tmp_path):
        result = support.make_project(
            TestMissingnessPlan.frame(informative),
            "y",
            budget=300,
            directory=tmp_path,
            strategies=tasks.Strategies(names=["missing_indicators"]),
            models=tasks.Candidates(families=["deep_learning"]),
        ).run()
        log = json.loads(
            (result.directory / "diagnostics/decision_log.json").read_text()
        )
        return result, [
            o
            for o in log["outcomes"]
            if o["technique"] == "missing_indicators@logistic_regression"
        ]

    def test_informative_gaps_are_reported_and_the_flags_are_not_ruled_out(
        self,
        tmp_path,
    ):
        result, outcomes = self.run(True, tmp_path)

        assert result.profile.plan.informative == ("gappy",)
        assert any(
            "missingness of 'gappy'" in finding
            for finding in result.profile.quality
        )
        assert not any("associated" in o.get("reason", "") for o in outcomes)

    def test_random_gaps_do_not_earn_missing_value_flags(self, tmp_path):
        result, outcomes = self.run(False, tmp_path)

        assert result.profile.plan.informative == ()
        assert outcomes and all(
            o["action"] == "reject"
            and "associated with the target" in o["reason"]
            for o in outcomes
        )
