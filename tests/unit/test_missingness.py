"""Tests that tell informative gaps from random ones."""

import dataclasses

import numpy
import pandas
import pytest

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.profiling import missingness
from scmle.models import registry
from scmle.preparation import preprocessing


class TestMissingness:
    """The missingness tests."""

    @staticmethod
    def sample(rows=1500, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "informative": rng.normal(size=rows),
                "random": rng.normal(size=rows),
                "sparse": rng.normal(size=rows),
                "complete": rng.normal(size=rows),
            }
        )
        target = pandas.Series(rng.integers(0, 2, rows))
        frame.loc[(target == 1) & (rng.random(rows) < 0.5), "informative"] = (
            numpy.nan
        )
        frame.loc[rng.random(rows) < 0.2, "random"] = numpy.nan
        frame.loc[rng.choice(rows, 5, replace=False), "sparse"] = numpy.nan
        return frame, target

    def test_gaps_that_follow_the_class_are_flagged_and_random_gaps_are_not(
        self,
    ):
        frame, target = self.sample()

        findings = missingness.Missingness(frame, target, True).assess(
            list(frame)
        )

        by_name = {f.column: f for f in findings}
        assert by_name["informative"].informative
        assert not by_name["random"].informative
        assert "sparse" not in by_name and "complete" not in by_name
        assert findings[0].column == "informative"

    def test_numeric_targets_use_a_rank_test(self):
        frame = self.sample()[0]
        value = frame["informative"].isna() * 3.0 + numpy.random.default_rng(
            1
        ).normal(size=len(frame))

        findings = missingness.Missingness(frame, value, False).assess(
            ["informative", "random"]
        )

        by_name = {f.column: f for f in findings}
        assert by_name["informative"].test == "mann-whitney"
        assert by_name["informative"].informative
        assert not by_name["random"].informative

    def test_many_columns_raise_the_bar_for_significance(self):
        rng = numpy.random.default_rng(3)
        frame = pandas.DataFrame(
            {
                f"c{i}": numpy.where(rng.random(800) < 0.3, numpy.nan, 1.0)
                for i in range(40)
            }
        )
        target = pandas.Series(rng.integers(0, 2, 800))

        findings = missingness.Missingness(frame, target, True).assess(
            list(frame)
        )

        assert len(findings) == 40
        assert not any(f.informative for f in findings)

    def test_indicators_are_added_only_for_flagged_columns(self):
        frame, target = self.sample()
        plan = data.Blueprint(
            numeric=("informative", "random", "complete"),
            categorical=(),
            informative=("informative",),
        )
        adapter = registry.Catalog.stock().get("logistic_regression")
        options = data.Preprocessing(
            scale=True, impute=True, missing="indicator"
        )

        fitted = (
            preprocessing.Candidate(plan=plan)
            .instantiate(adapter, tasks.Task.BINARY, 0, options=options)
            .fit(frame, target)
        )

        names = list(fitted.steps[0][1].get_feature_names_out())
        flags = [name for name in names if "missingindicator" in name]
        assert len(flags) == 1 and "informative" in flags[0]

    def test_monotonic_signs_that_missing_indicators_would_misalign_are_refused(
        self,
    ):
        plan = data.Blueprint(
            numeric=("informative", "random", "complete"),
            categorical=(),
            informative=("informative",),
            monotonic={"random": 1},
        )
        adapter = registry.Catalog.stock().get("hist_gradient_boosting")
        options = data.Preprocessing(
            scale=False, impute=True, missing="indicator"
        )

        with pytest.raises(errors.ConfigError, match="monotonic"):
            preprocessing.Candidate(plan=plan).instantiate(
                adapter, tasks.Task.BINARY, 0, options=options
            )
        with pytest.raises(errors.ConfigError, match="monotonic"):
            preprocessing.Candidate(plan=plan).instantiate(
                adapter,
                tasks.Task.BINARY,
                0,
                options=dataclasses.replace(
                    options, missing="median", select=True
                ),
            )
