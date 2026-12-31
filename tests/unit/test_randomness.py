"""Keyed random streams: reproducible, independent, order-free."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy
import pytest

from scmle.contracts import qualification
from scmle.runtime import randomness

ROOT = Path(__file__).parents[2]


SCRIPT = """
import json
from scmle.contracts import qualification as q
from scmle.runtime import randomness

checks = []
for index, name in enumerate(("alpha", "beta", "gamma")):
    rng = randomness.Stream(seed=42, component=name, index=index).spawn()
    checks.append(
        q.Check(
            identifier=name,
            null="x is independent of y",
            statistic=float(rng.standard_normal()),
            p_value=float(rng.random()),
            interval=None,
            effect=float(rng.random()),
            n=100,
            decision=q.Decision.PASS,
            subset=q.Subset.EXPLORATION,
            seeds=randomness.Stream(
                seed=42, component=name, index=index
            ).path(),
            tier=q.Tier.UNVERIFIED,
        ).encode()
    )
print(json.dumps(checks, sort_keys=True))
"""


class TestRandomness:
    """The randomness tests."""

    @staticmethod
    def draw(rng, size=1000):
        return rng.random(size)

    def test_same_key_gives_a_bit_identical_stream(self):
        first = self.draw(
            randomness.Stream(seed=7, component="missingness", index=0).spawn()
        )
        second = self.draw(
            randomness.Stream(seed=7, component="missingness", index=0).spawn()
        )
        assert first.tobytes() == second.tobytes()

    def test_adding_a_component_never_changes_another_stream(self):
        alone = self.draw(
            randomness.Stream(seed=7, component="alpha", index=0).spawn()
        )
        randomness.Stream(seed=7, component="beta", index=0).spawn().random(50)
        after_another = self.draw(
            randomness.Stream(seed=7, component="alpha", index=0).spawn()
        )
        assert alone.tobytes() == after_another.tobytes()

    def test_request_order_does_not_matter(self):
        forward = [
            self.draw(
                randomness.Stream(seed=3, component=name).spawn()
            ).tobytes()
            for name in ("a", "b", "c")
        ]
        backward = [
            self.draw(
                randomness.Stream(seed=3, component=name).spawn()
            ).tobytes()
            for name in ("c", "b", "a")
        ][::-1]
        assert forward == backward

    @pytest.mark.parametrize(
        "other",
        [
            {"seed": 8, "component": "alpha", "index": 0},
            {"seed": 7, "component": "beta", "index": 0},
            {"seed": 7, "component": "alpha", "index": 1},
        ],
    )
    def test_any_key_change_changes_the_stream(self, other):
        base = self.draw(
            randomness.Stream(seed=7, component="alpha", index=0).spawn()
        )
        changed = self.draw(randomness.Stream(**other).spawn())
        assert base.tobytes() != changed.tobytes()

    def test_distinct_components_are_uncorrelated(self):
        size = 20000
        left = (
            randomness.Stream(seed=11, component="alpha")
            .spawn()
            .standard_normal(size)
        )
        right = (
            randomness.Stream(seed=11, component="beta")
            .spawn()
            .standard_normal(size)
        )
        # Under independence |r| has sd 1/sqrt(n) ~ 0.007; 0.05 is ~7 sd.
        assert abs(float(numpy.corrcoef(left, right)[0, 1])) < 0.05

    def test_component_names_are_hashed_stably_not_with_python_hash(self):
        first = (
            randomness.Stream(seed=1, component="x")
            .sequence()
            .generate_state(2)
        )
        assert (
            first.tolist()
            == randomness.Stream(seed=1, component="x")
            .sequence()
            .generate_state(2)
            .tolist()
        )
        assert (
            randomness.Stream(seed=1, component="x").words()
            == randomness.Stream(seed=2, component="x").words()
        )
        assert (
            randomness.Stream(seed=1, component="x").words()
            != randomness.Stream(seed=1, component="y").words()
        )

    def test_seed_path_records_the_key(self):
        assert randomness.Stream(seed=7, component="alpha", index=2).path() == (
            7,
            "alpha",
            2,
        )

    def test_integer_seed_is_deterministic_and_in_range(self):
        value = randomness.Stream(seed=7, component="alpha", index=0).narrow()
        assert (
            value
            == randomness.Stream(seed=7, component="alpha", index=0).narrow()
        )
        assert 0 <= value < 2**32
        assert (
            value
            != randomness.Stream(seed=7, component="beta", index=0).narrow()
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            (-1, "a", 0),
            (True, "a", 0),
            (1, "  ", 0),
            (1, "a", -1),
            (1, "a", 1.5),
        ],
    )
    def test_invalid_keys_are_rejected(self, arguments):
        seed, component, index = arguments
        with pytest.raises(ValueError):
            randomness.Stream(seed=seed, component=component, index=index)

    @staticmethod
    def run_in_new_process(hash_seed):
        completed = subprocess.run(
            [sys.executable, "-c", SCRIPT],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        return completed.stdout.strip()

    def test_check_lists_are_bit_identical_across_processes(self):
        first = self.run_in_new_process("1")
        second = self.run_in_new_process("999")
        assert first == second
        records = json.loads(first)
        assert [record["identifier"] for record in records] == [
            "alpha",
            "beta",
            "gamma",
        ]
        assert all(qualification.Check.decode(record) for record in records)
