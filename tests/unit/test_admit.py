"""The leakage screen is priced at, and given, what the minimum run spares."""

import dataclasses
import functools
import math

import numpy
import pandas
import pytest

from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.pipeline import fingerprint
from scmle.pipeline import pricing
from scmle.pipeline import profiler
from scmle.runtime import budget

# Internet-Advertisements as the reservation stage sees it (labelled rows,
# feature columns, classes); `tests/unit/test_refusal.py` WIDE.
ADVERTISEMENTS = (3279, 1558, 2)
# Its screen at a 30 s budget, 2026-12-04 (OMP_NUM_THREADS=1, one run at a
# time, load average 4-8, 80 % development sample): the real scan's own
# predicted seconds (`reckon`, the report's `seconds`) and the wall
# seconds of `vetting.Vetting.vet`, the probe declined for want of time. With the
# allotment of `pricing.Price.allot` (3.86 s) the scan still ran, in 2.11 s.
FORESEEN = 2.72
MEASURED = 2.12


@dataclasses.dataclass(frozen=True)
class Report:
    """The part of a screen report `profiler.Profiler.sieve` reads."""

    rationale: str


class TestAdmit:
    """The admit tests."""

    @staticmethod
    def config(seconds):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            resources=tasks.Resources(budget=seconds),
        )

    @staticmethod
    def table(rows, columns, seed=0):
        generator = numpy.random.default_rng(seed)
        target = generator.integers(0, 2, rows)
        frame = pandas.DataFrame(
            target[:, None] + generator.normal(size=(rows, columns)),
            columns=[f"c{j}" for j in range(columns)],
        )
        frame["y"] = target
        return frame

    @staticmethod
    def least(columns, classes):
        kept = settings.Cost.undercut(math.ceil(pricing.KEPT * columns))
        return max(
            kept, pricing.Price(columns=columns, classes=classes).dismiss()
        )

    def test_the_screen_is_priced_at_what_the_minimum_run_spares(self):
        rows, columns, classes = ADVERTISEMENTS
        price = pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=30
        ).sift()
        assert price == pytest.approx(
            pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).spare()
        )
        assert (
            self.least(columns, classes) <= price < 30 * settings.SCREEN_SHARE
        )
        # The screen this table gets runs inside the price, scan and all.
        assert MEASURED <= FORESEEN <= price

    def test_the_minimum_run_of_a_squeezed_screen_is_the_budget(self):
        rows, columns, classes = ADVERTISEMENTS
        reserve = budget.Reserve(30)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        assert reserve.minimum() == pytest.approx(30)
        reserve.admit()

    def test_a_screen_that_took_its_whole_share_would_not_fit(self):
        # Why the run must give the screen no more than its price: the screen
        # stops only at its own limit, and a 30 s run of this table has no
        # room for the share.
        rows, columns, classes = ADVERTISEMENTS
        reserve = budget.Reserve(30)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        estimated = pricing.Price.estimate(rows, columns, classes, 30)
        price = pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=30
        ).sift()
        reserve.admit(estimated)
        with pytest.raises(errors.BlockedError):
            reserve.admit(estimated - price + 30 * settings.SCREEN_SHARE)

    def test_a_screen_that_cannot_be_spared_its_least_scan_is_refused(self):
        # Bioresponse at 30 s: the run spares the screen 0.70 s, under its least
        # scan, so it is priced at its share and refused, not admitted with a
        # screen squeezed to a sure decline.
        rows, columns, classes = (3751, 1776, 2)
        room = pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=30
        ).spare()
        assert 0 < room < self.least(columns, classes)
        price = pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=30
        ).sift()
        assert price == pytest.approx(30 * settings.SCREEN_SHARE)
        reserve = budget.Reserve(30)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        with pytest.raises(errors.BlockedError):
            reserve.admit()

    def test_a_roomy_budget_keeps_the_whole_share(self):
        rows, columns, classes = ADVERTISEMENTS
        assert pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=600
        ).sift() == pytest.approx(
            min(
                planning.Shape(
                    rows=rows, columns=columns, classes=classes
                ).bound(),
                600 * settings.SCREEN_SHARE,
            )
        )
        frame = self.table(20, columns)
        spec = self.config(600)
        assert pricing.Price.allot(spec, frame, tasks.Task.BINARY, rows) is None

    def test_the_run_gives_the_screen_the_price_it_was_admitted_at(self):
        rows, columns, classes = ADVERTISEMENTS
        frame = self.table(20, columns)
        allotted = pricing.Price.allot(
            self.config(30), frame, tasks.Task.BINARY, rows
        )
        assert allotted == pytest.approx(
            pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).sift()
        )

    def test_the_allotment_read_at_more_rows_is_never_above_the_price(self):
        # Read at the whole data's rows, which are never fewer than those
        # labelled; `spare` does not grow with rows above the baselines' skip.
        for columns in (5, 50, 300, 1558, 3000):
            for classes in (0, 2, 5, 26):
                for seconds in (10, 30, 60, 120):
                    previous = None
                    for rows in range(
                        fingerprint.MIN_DIFFICULTY_ROWS, 8000, 50
                    ):
                        room = pricing.Price(
                            rows=rows,
                            columns=columns,
                            classes=classes,
                            budget=seconds,
                        ).spare()
                        if previous is not None:
                            assert room <= previous + 1e-9, (rows, columns)
                        previous = room

    def test_sieve_runs_the_screen_at_its_allotment(self, monkeypatch):
        rows, columns, classes = ADVERTISEMENTS
        frame = self.table(20, columns)
        seen = {}

        def vet(*args, **kwargs):
            seen.update(kwargs)
            return Report("work limit for a 25.7 s time budget")

        monkeypatch.setattr(vetting.Vetting, "vet", vet)
        names = [c for c in frame.columns if c != "y"]
        found = profiler.Profiler(self.config(30)).sieve(
            frame, names, tasks.Task.BINARY, rows
        )
        limit = seen["time_budget_seconds"] * settings.SCREEN_SHARE
        assert limit == pytest.approx(
            pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).sift()
        )
        assert found.rationale.startswith("work limit of 3.9 s")
        assert "30 s time budget" in found.rationale

    def test_a_squeezed_screen_declines_within_its_reading(self):
        # 300 rows of 200 columns at 8 s: the minimum run spares the screen
        # 0.19 s, under its least scan, so the real screen declines before
        # proposing, and says so with the run's own budget.
        rows, columns, seconds = 300, 200, 8
        room = pricing.Price(
            rows=rows, columns=columns, classes=2, budget=seconds
        ).spare()
        assert 0 < room < self.least(columns, 2)
        frame = self.table(rows, columns)
        names = [c for c in frame.columns if c != "y"]
        found = profiler.Profiler(self.config(seconds)).sieve(
            frame,
            names,
            tasks.Task.BINARY,
            None,
        )
        assert found.rationale.startswith("work limit of 0.2 s")
        assert f"{seconds} s time budget" in found.rationale
        assert len(found.unchecked) == columns

    def test_every_squeezed_shape_is_admitted(self, monkeypatch):
        # A squeezed screen is priced at what the minimum run spares, so that
        # run must fit its budget exactly, not refuse on the order its floats
        # were summed in (2,000 x 3,000 regression at 38 s came to
        # 38.00000000000001 s). `planning.Shape.bound` is pure and slow: read it once.
        monkeypatch.setattr(
            planning.Shape, "bound", functools.cache(planning.Shape.bound)
        )
        squeezed = 0
        for rows in (500, 1000, 2000, 3279, 5000, 8000):
            for columns in (200, 500, 1000, 1558, 2000, 3000):
                for classes in (0, 2, 26):
                    for seconds in range(8, 90):
                        # `planning.Shape.bound` is slow; only a room under the share
                        # and over the least scan can be the price.
                        room = pricing.Price(
                            rows=rows,
                            columns=columns,
                            classes=classes,
                            budget=seconds,
                        ).spare()
                        share = seconds * settings.SCREEN_SHARE
                        if not self.least(columns, classes) <= room < share:
                            continue
                        price = pricing.Price(
                            rows=rows,
                            columns=columns,
                            classes=classes,
                            budget=seconds,
                        ).sift()
                        if price != room:
                            continue
                        squeezed += 1
                        reserve = budget.Reserve(float(seconds))
                        reserve.provision(
                            rows, columns, classes, pricing.Price.estimate
                        )
                        assert reserve.minimum() <= seconds, (
                            rows,
                            columns,
                            classes,
                            seconds,
                        )
                        reserve.admit()
        assert squeezed >= 100
