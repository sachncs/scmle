"""Inner cross-validation keeps entities together and time in order."""

import itertools

import numpy
import pandas

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.data.splitting import inner_cv
import scmle.models.registry
from scmle.preparation import strategies


class TestInnerCv:
    """The inner cv tests."""

    @staticmethod
    def grouped_frame(groups=12, per_group=15, seed=0):
        rng = numpy.random.default_rng(seed)
        rows = groups * per_group
        frame = pandas.DataFrame(
            {
                "unit": numpy.repeat(
                    [f"u{i}" for i in range(groups)], per_group
                ),
                "day": numpy.tile(
                    pandas.date_range("2024-01-01", periods=per_group), groups
                ),
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
            }
        )
        target = pandas.Series(
            (frame.a + rng.normal(scale=0.5, size=rows) > 0).astype(int)
        )
        return frame, target

    def test_groups_never_straddle_inner_folds(self):
        frame, target = self.grouped_frame()
        splitter = inner_cv.Splitter(3, group="unit")
        seen = set()
        for train, validation in splitter.split(frame, target):
            assert not set(frame.unit.iloc[train]) & set(
                frame.unit.iloc[validation]
            )
            seen |= set(validation)
        assert seen == set(range(len(frame)))  # a partition: every row once

    def test_time_folds_are_contiguous_periods(self):
        frame, target = self.grouped_frame()
        shuffled = frame.sample(frac=1, random_state=1).reset_index(drop=True)
        splitter = inner_cv.Splitter(3, time="day")
        spans = []
        for split in splitter.split(shuffled, target):
            days = shuffled.day.iloc[split[1]]
            spans.append((days.min(), days.max()))
        spans.sort()
        for earlier, later in itertools.pairwise(spans):
            assert earlier[1] <= later[0]  # periods do not interleave

    def test_unstructured_data_falls_back_to_stratified_folds(self):
        frame, target = self.grouped_frame()
        splitter = inner_cv.Splitter(3, classification=True, seed=1)
        for split in splitter.split(frame[["a", "b"]], target):
            assert 0.2 < target.iloc[split[1]].mean() < 0.8

    @staticmethod
    def plan(**kwargs):
        return data.Blueprint(numeric=("a", "b"), categorical=(), **kwargs)

    def test_calibration_strategy_uses_the_structured_splitter(self):
        registry = scmle.models.registry.Catalog.stock()
        strategy = strategies.Strategy.lookup("calibrated")
        candidate = strategy.build(
            self.plan(group="unit"),
            registry.get("random_forest"),
            tasks.Task.BINARY,
            0,
        )
        assert isinstance(candidate.cv, inner_cv.Splitter)
        assert candidate.cv.group == "unit"
        frame, target = self.grouped_frame()
        candidate.fit(frame, target)
        assert candidate.predict_proba(frame).shape == (len(frame), 2)

    def test_stack_members_are_full_pipelines_cross_fitted_by_group(self):
        registry = scmle.models.registry.Catalog.stock()
        params = {
            "members": [{"model": "decision_tree"}, {"model": "extra_trees"}]
        }
        from scmle.preparation import preprocessing

        stack = preprocessing.Candidate(
            plan=self.plan(group="unit")
        ).instantiate(
            registry.get("stacking"),
            tasks.Task.BINARY,
            0,
            params,
        )
        assert isinstance(stack.cv, inner_cv.Splitter)
        frame, target = self.grouped_frame()
        stack.fit(frame, target)
        assert stack.predict_proba(frame).shape == (len(frame), 2)
        # Raw frames (with the group column) go in; members preprocess themselves.
        assert all(
            hasattr(member, "named_steps") for member in stack.estimators_
        )
