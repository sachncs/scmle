"""Tests for the attack space and the D8 feasibility filter.

The filter is a deterministic check (ml_testing.md section 0): every planted
violation must be counted, and after `Constraints.repair` none may remain.
"""

import dataclasses

import numpy
import pandas
import pytest

from scmle.contracts import data
from scmle.evaluation.adversarial import constraints
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from tests import planted


class Mixed:
    """A problem with a categorical, an integer and a one-hot group.

    Attributes:
        problem: The clean binary problem with extra columns.
        inputs: Its diagnostic input, `kind` categorical.
    """

    def __init__(self, seed: int = 0) -> None:
        """Adds the columns to the clean binary problem.

        Args:
            seed: The seed.
        """
        clean = planted.Planted.binary(seed, 100)
        rng = numpy.random.default_rng(seed)
        frames = []
        for frame in (clean.reference, clean.features):
            extra = frame.copy()
            extra["kind"] = rng.choice(["a", "b", "c"], len(frame))
            extra["count"] = rng.integers(0, 10, len(frame))
            hot = rng.integers(0, 3, len(frame))
            for place in range(3):
                extra[f"hot{place}"] = (hot == place).astype(int)
            frames.append(extra)
        self.problem = dataclasses.replace(
            clean, reference=frames[0], features=frames[1]
        )
        numeric = tuple(c for c in frames[1].columns if c != "kind")
        self.inputs = dataclasses.replace(
            self.problem.inputs(),
            plan=data.Blueprint(numeric=numeric, categorical=("kind",)),
        )

    def rules(self) -> constraints.Constraints:
        """The constraints, with the one-hot group declared.

        Returns:
            The inferred constraints.
        """
        space = constraints.Space.fit(self.inputs)
        return constraints.Constraints.infer(
            space, self.inputs, onehot=[("hot0", "hot1", "hot2")]
        )


class TestSpace:
    def test_round_trip_restores_the_frame(self):
        mixed = Mixed()
        space = constraints.Space.fit(mixed.inputs)
        frame = mixed.inputs.features
        back = space.frame(space.matrix(frame))
        pandas.testing.assert_frame_equal(
            back, frame.reset_index(drop=True), check_dtype=False
        )
        assert back["kind"].tolist() == frame["kind"].tolist()

    def test_numeric_columns_are_standardised(self):
        mixed = Mixed()
        space = constraints.Space.fit(mixed.inputs)
        matrix = space.matrix(mixed.inputs.reference)
        place = space.columns.index("signal")
        assert abs(matrix[:, place].mean()) < 1e-9
        assert matrix[:, place].std() == pytest.approx(1.0)
        assert not space.numeric[space.columns.index("kind")]

    def test_unseen_codes_decode_to_a_level(self):
        mixed = Mixed()
        space = constraints.Space.fit(mixed.inputs)
        matrix = space.matrix(mixed.inputs.features.iloc[:3])
        matrix[:, space.columns.index("kind")] = 99.0
        assert set(space.frame(matrix)["kind"]) <= {"a", "b", "c"}


class TestConstraints:
    def test_immutables_are_inferred(self):
        rules = Mixed().rules()
        columns = rules.space.columns
        fixed = dict(zip(columns, rules.fixed, strict=True))
        assert fixed["group"]
        assert fixed["kind"]
        assert not fixed["signal"]
        assert rules.integral[columns.index("count")]
        assert rules.mask()[columns.index("group")] == 0.0

    def test_every_planted_violation_is_counted(self):
        mixed = Mixed()
        rules = mixed.rules()
        space = rules.space
        original = space.matrix(mixed.inputs.features.iloc[:4])
        broken = original.copy()
        columns = space.columns
        broken[0, columns.index("group")] += 1.0
        broken[1, columns.index("signal")] = rules.high[columns.index("signal")]
        broken[1, columns.index("signal")] += 1.0
        broken[2, columns.index("count")] += (
            0.5 / space.scale[columns.index("count")]
        )
        broken[3, columns.index("hot0")] = space.scaled(
            numpy.ones((1, space.width))
        )[0, columns.index("hot0")]
        broken[3, columns.index("hot1")] = space.scaled(
            numpy.ones((1, space.width))
        )[0, columns.index("hot1")]
        assert rules.violations(original, original).tolist() == [0, 0, 0, 0]
        assert (rules.violations(original, broken) >= 1).all()

    def test_repair_leaves_no_violation(self):
        mixed = Mixed()
        rules = mixed.rules()
        original = rules.space.matrix(mixed.inputs.features)
        rng = numpy.random.default_rng(3)
        attacked = original + rng.normal(0, 2.0, original.shape)
        assert rules.violations(original, attacked).sum() > 0
        repaired = rules.repair(original, attacked)
        assert rules.violations(original, repaired).sum() == 0

    def test_directions_move_only_mutable_columns(self):
        rules = Mixed().rules()
        moves = rules.directions(50, numpy.random.default_rng(0))
        assert set(numpy.unique(numpy.abs(moves))) <= {0.0, 1.0}
        assert (moves[:, numpy.asarray(rules.fixed)] == 0).all()


class TestStrikes:
    def test_raw_and_feasible_successes_are_reported_apart(self):
        problem = planted.Planted.binary(0, 100)
        bridge = estimator.Bridge.wrap(problem.inputs())
        rules = bridge.constraints
        original = bridge.decision.space.matrix(problem.features.iloc[:20])
        clean = bridge.decision.labels(original)
        moved = original.copy()
        group = bridge.decision.space.columns.index("group")
        moved[:, group] += 5.0
        strikes = decisions.Strikes.measure(
            bridge.decision, rules, original, clean, moved
        )
        summary = strikes.summary(0.1)
        assert summary["violating"] == 20
        assert summary["feasible"] == 0
        assert summary["excluded"] == summary["raw"]

    def test_successes_allow_float32_rounding(self):
        strikes = decisions.Strikes(
            flipped=numpy.array([True, True]),
            raw=numpy.array([0.1 + 4e-8, 0.11]),
            feasible=numpy.array([True, True]),
            distance=numpy.array([0.1 + 4e-8, 0.11]),
            violations=numpy.array([0, 0]),
            rows=numpy.zeros((2, 1)),
        )
        assert strikes.successes(0.1).tolist() == [True, False]
