"""The C14 row cap keeps every rare class up to its floor.

A uniform draw of `cache.ROWS` rows left shuttle, helena, wine-quality-white
and creditcard with classes of 1-4 rows (plan/claims/c2.md, cause 2;
plan/claims/c14.md, causes 3-4); the cap tops each class up to `FLOOR`.
"""

import pytest

from benchmarks.evidence.refusal import cache
from scmle.data.splitting.splitters import partitions


class TestFloor:
    """The class floor and the sampler that keeps it."""

    def test_the_floor_is_twice_the_fewest_scored_rows(self):
        assert cache.FLOOR == 2 * partitions.MIN_SCORED_ROWS == 14
        assert (
            cache.FLOOR - partitions.MIN_TEST_CLASS_ROWS
            >= partitions.MIN_SCORED_ROWS
        )

    def test_every_class_reaches_the_floor_after_the_same_draw(self):
        uniform = cache.fetch("load_wine", rows=30)
        kept = cache.fetch("load_wine", rows=30, target="target")
        assert len(uniform) == 30
        assert kept["target"].value_counts().min() >= cache.FLOOR
        head = kept.iloc[: len(uniform)].reset_index(drop=True)
        assert head.equals(uniform)

    def test_a_class_with_enough_rows_adds_nothing(self):
        uniform = cache.fetch("load_wine", rows=120)
        kept = cache.fetch("load_wine", rows=120, target="target")
        assert kept.equals(uniform)

    def test_shuttle_keeps_its_rare_classes(self):
        if not cache.cached(40685):
            pytest.skip("OpenML 40685 is not cached")
        frame = cache.fetch(40685, target="class")
        counts = frame["class"].value_counts()
        assert counts.size == 7
        # Its smallest class has 10 rows in the full table, all kept.
        assert counts.min() == 10
