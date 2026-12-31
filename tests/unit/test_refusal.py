"""C14 refuses only when it should: preparation, reserve, seal and leaks."""

import json
import math
import pathlib

import numpy
import pandas
import pytest
from scipy import stats

from benchmarks import acceptance
from benchmarks.evidence import custody
from benchmarks.evidence import quality
from benchmarks.evidence import refusal
import benchmarks.evidence.budget
from benchmarks.evidence.refusal import openml
from benchmarks.evidence.refusal import roster
from benchmarks.evidence.refusal import trial
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen.settings import SCAN_SECONDS
from scmle.assurance.admissibility.screen.settings import SCREEN_SHARE
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.pipeline import fingerprint
from scmle.pipeline import pricing
from scmle.pipeline import profiler
from scmle.runtime import budget

# Uncapped preparation (`pricing.Price.rest`) of 35 real tables of C14: the 30
# of custody's `development` split and the five wide ones of `validation`
# (tables fabert, Bioresponse, isolet, gina, Internet-Advertisements), measured
# 2026-12-02: wall seconds from `Project(...)` to the training stage less
# the leakage screen, the difficulty baselines and the label-noise check
# (each timed by wrapping it), at a 120 s budget, OMP_NUM_THREADS=1, four
# runs at a time (C14's `PARALLEL`) at load average 90-110; the shape as
# the reservation stage sees it (labelled rows, feature columns, classes).
# Then the columns inspection kept for the screen (whole table). Last, the
# leakage screen at a 30 s budget, remeasured 2026-12-04 after wave 8
# (columns that cannot pass the ceiling left out of the family, proposing
# priced by column kind), when the 2026-12-02 figures had gone stale (six
# tables that declined then ran): `vetting.Vetting.vet` timed by wrapping it inside
# `Profiler.profile` at its full share (before `pricing.Price.allot`), on an 80 %
# development sample (`frame.sample(frac=0.8, random_state=0)` of the
# table `cache.fetch` reads; the run's own split differs), OMP_NUM_THREADS=1,
# one table at a time, at load average 4.3-8.1 (not the 108 of the first
# measurement, so seconds are not comparable across the two): whether it
# declined for its work limit, and its wall seconds. Rows: (table, rows,
# columns, classes, wall seconds, columns kept, declined at 30 s, screen
# seconds at 30 s).
MEASURED = (
    ("fabert", 4000, 800, 7, 6.51, 794, False, 1.69),
    ("bioresponse", 3751, 1776, 2, 7.97, 1776, True, 0.47),
    ("isolet", 4000, 617, 26, 7.61, 617, True, 0.31),
    ("gina", 3153, 970, 2, 8.11, 970, False, 1.17),
    ("cnae_9", 1080, 856, 9, 3.67, 856, False, 1.03),
    ("internet_advertisements", 3279, 1558, 2, 11.99, 1558, False, 2.12),
    ("micro_mass", 571, 1300, 20, 6.23, 1082, False, 0.66),
    ("har", 4000, 561, 6, 6.92, 561, True, 0.26),
    ("madelon", 2600, 500, 2, 4.59, 500, False, 1.83),
    ("madeline", 3140, 259, 2, 3.69, 259, False, 0.95),
    ("semeion", 1593, 256, 10, 2.08, 256, False, 0.57),
    ("arcene", 100, 10000, 2, 44.02, 9920, True, 1.51),
    ("nomao", 4000, 118, 2, 2.53, 118, False, 0.86),
    ("spambase", 4000, 57, 2, 2.17, 57, False, 0.23),
    ("miniboone", 4000, 50, 2, 2.27, 50, False, 0.35),
    ("volkert", 4000, 180, 10, 3.22, 147, False, 1.72),
    ("adult", 4000, 14, 2, 1.77, 14, False, 0.24),
    ("airlines", 4000, 7, 2, 1.66, 7, False, 0.17),
    ("digits", 1797, 64, 10, 1.66, 61, False, 0.38),
    ("first_order_theorem_proving", 4000, 51, 6, 2.17, 51, False, 0.47),
    ("house_prices_nominal", 1460, 79, 0, 1.79, 77, False, 0.51),
    ("gesturephasesegmentationprocessed", 4000, 32, 5, 1.96, 32, False, 0.46),
    ("topo_2_1", 4000, 266, 0, 2.56, 260, False, 2.30),
    ("pendigits", 4000, 16, 10, 1.81, 16, False, 0.30),
    ("yprop_4_1", 4000, 251, 0, 2.00, 207, False, 0.75),
    ("space_ga", 3107, 6, 0, 1.42, 6, False, 0.42),
    ("grid_stability", 4000, 12, 0, 1.66, 12, False, 0.19),
    ("ionosphere", 351, 34, 2, 1.59, 33, False, 1.37),
    ("segment", 2310, 19, 7, 1.48, 18, False, 0.34),
    ("analcatdata_authorship", 841, 70, 4, 1.72, 70, False, 0.38),
    ("kc2", 522, 21, 2, 1.57, 21, False, 1.04),
    ("eucalyptus", 736, 19, 5, 1.43, 19, False, 2.25),
    ("wine_red_quality", 1599, 11, 0, 1.38, 11, False, 0.31),
    ("health_insurance", 4000, 11, 0, 1.26, 11, False, 0.18),
    ("pc1", 1109, 21, 2, 1.35, 21, False, 0.90),
)
# The wide validation tables C14 refused at 30 s, as the reservation stage
# sees them: (rows, columns, classes).
WIDE = {
    "gina": (3153, 970, 2),
    "bioresponse": (3751, 1776, 2),
    "internet_advertisements": (3279, 1558, 2),
    "fabert": (4000, 800, 7),
}


# Still refused at 30 s: the minimum run of Bioresponse is 33.8 s (33 s is
# the smallest budget that fits, the screen then allotted what it spares):
# `rest` 15.5 s (8.0 s measured), the screen at its 4.5 s share, since the
# minimum run spares it 0.70 s, under its least scan of 2.58 s, the
# label-noise check 1.5 s, the linear trial 5.1 s and the reserve's floor
# 7.2 s. Admitting it needs `rest` <= 13.6 s, a fitted 9.3 s under the
# 1.46 margin. No form tried on the 35 tables
# gets there while staying a 95 % bound (2026-12-03): a text-cell term
# for Internet-Advertisements' 1,555 non-numeric columns (the only wide
# table with any) gives 15.1 s; a class term (`describe` grows a tree per
# class above two) 14.1 s, and leave-one-out it misses 4 of 35 against
# the type-blind model's 3; a columns-squared term 16.0 s. Bioresponse is
# simply fast for its size (measured 0.75 of fitted), and a prediction
# bound cannot single it out. Strict, so a fix shows.
UNMET = pytest.mark.xfail(
    strict=True, raises=errors.BlockedError, reason="estimate exceeds 30 s"
)


class TestRefusal:
    """The refusal tests."""

    @staticmethod
    def portrait(frame):
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY, 0.0
        )

    def test_the_profile_withholds_levels_rarer_than_the_anonymity_floor(self):
        rows = 200
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "name": [f"person {i:04d} zq" for i in range(rows)],
                "region": rng.choice(["north", "south"], rows),
                "x": rng.normal(size=rows),
            }
        )
        frame["region"] = frame["region"].where(
            frame.index != 0, "hamlet rarely seen"
        )
        frame["y"] = (frame["x"] > 0).astype(int)

        statistics = self.portrait(frame).statistics
        written = json.dumps(statistics)

        for column in ("name", "region"):
            top = statistics[column]["top"]
            assert all(count >= artifacts.FLOOR for count in top.values())
        assert "person 0000 zq" not in written
        assert "hamlet rarely seen" not in written
        assert set(statistics["region"]["top"]) == {"north", "south"}
        # `columns.Categorical` lists five levels; every name is unique.
        assert statistics["name"]["withheld"] == 5
        assert statistics["region"]["withheld"] == 1

    @staticmethod
    def fit(table):
        design = numpy.array(
            [[1.0, row[1], row[2], row[1] * row[2]] for row in table],
            dtype=float,
        )
        seconds = numpy.array([row[4] for row in table])
        weights = 1.0 / seconds
        found, *ignored = numpy.linalg.lstsq(
            design * weights[:, None], seconds * weights, rcond=None
        )
        return found, design, seconds

    def test_the_fit_covers_the_wide_validation_tables(self):
        named = {row[0] for row in MEASURED}
        assert set(WIDE) | {"isolet"} <= named
        assert len(MEASURED) == 35

    def test_the_rest_coefficients_are_the_relative_least_squares_fit(self):
        found, *ignored = self.fit(MEASURED)
        stated = (
            pricing.REST_BASE,
            pricing.REST_ROW,
            pricing.REST_COLUMN,
            pricing.REST_CELL,
        )
        for value, coefficient in zip(found, stated, strict=True):
            assert coefficient == pytest.approx(
                max(value, 0.0), rel=0.1, abs=1e-7
            )

    def test_the_rest_margin_is_the_upper_prediction_bound_of_the_ratios(self):
        seconds = self.fit(MEASURED)[2]
        plain = numpy.array(
            [
                pricing.Price(rows=row[1], columns=row[2]).rest()
                / pricing.REST_MARGIN
                for row in MEASURED
            ]
        )
        logs = numpy.log(seconds / plain)
        n = len(logs)
        bound = math.exp(
            logs.mean()
            + stats.t.ppf(1 - pricing.REST_ALPHA, n - 1)
            * logs.std(ddof=1)
            * math.sqrt(1 + 1 / n)
        )
        assert bound == pytest.approx(pricing.REST_MARGIN, rel=0.05)

    def test_the_rest_misses_are_few_and_the_recorded_ones(self):
        # The bound is a 1 - REST_ALPHA prediction bound, not a maximum: report
        # the misses rather than narrow the set.
        missed = sorted(
            row[0]
            for row in MEASURED
            if pricing.Price(rows=row[1], columns=row[2]).rest() < row[4]
        )
        assert len(missed) <= math.ceil(pricing.REST_ALPHA * len(MEASURED))
        assert missed == ["har", "isolet"]

    def test_the_rest_bounds_four_of_the_five_wide_validation_tables(self):
        # All five wide validation tables, isolet included: it is one of the
        # two misses a 95 % bound allows on 35 tables (7.0 s against 7.6 s),
        # recorded here rather than left out of the set.
        validation = set(WIDE) | {"isolet"}
        missed = sorted(
            name
            for name, rows, columns, ignored, wall, *ignored in MEASURED
            if name in validation
            and pricing.Price(rows=rows, columns=columns).rest() < wall
        )
        assert missed == ["isolet"]

    def test_kept_is_the_least_share_of_columns_inspection_kept(self):
        shares = [row[5] / row[2] for row in MEASURED]
        assert min(shares) >= pricing.KEPT
        assert min(shares) - pricing.KEPT < 0.01
        assert 1 / (len(shares) + 1) <= pricing.REST_ALPHA

    def test_a_sure_decline_is_a_measured_decline_within_its_price(self):
        for (
            name,
            rows,
            columns,
            classes,
            *ignored,
            declined,
            seconds,
        ) in MEASURED:
            price = pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).sift()
            if pricing.Price(columns=columns, budget=30).declines():
                assert (
                    price
                    == pricing.Price(columns=columns, classes=classes).dismiss()
                ), name
                assert declined, name
                assert seconds <= price, name
        # Since wave 8 priced proposing by column kind, a shape alone proves a
        # decline at 30 s only for arcene. Bioresponse still declines on its
        # data (0.47 s) and Internet-Advertisements now runs (2.12 s); both are
        # priced as screens that may run.
        sure = [
            row[0]
            for row in MEASURED
            if pricing.Price(columns=row[2], budget=30).declines()
        ]
        assert sure == ["arcene"]

    def test_every_measured_decline_is_within_the_price_of_a_decline(self):
        # Not only the sure ones: arcene took 1.51 s, over `SCAN_SECONDS`.
        declined = [row for row in MEASURED if row[6]]
        assert sorted(row[0] for row in declined) == [
            "arcene",
            "bioresponse",
            "har",
            "isolet",
        ]
        for name, ignored, columns, classes, *ignored, seconds in declined:
            assert (
                seconds
                <= pricing.Price(columns=columns, classes=classes).dismiss()
            ), name
        assert max(row[7] for row in declined) > SCAN_SECONDS

    def test_a_screen_that_may_run_is_priced_at_its_share(self):
        # gina at 30 s: the lower bound of its proposing work is under the
        # share, and the screen did run (2.5 s).
        rows, columns, classes = WIDE["gina"]
        assert pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=30
        ).sift() == pytest.approx(30 * SCREEN_SHARE)
        # A roomy budget never prices a sure decline.
        assert pricing.Price(
            rows=rows, columns=columns, classes=classes, budget=600
        ).sift() == pytest.approx(
            min(
                planning.Shape(
                    rows=rows, columns=columns, classes=classes
                ).bound(),
                600 * SCREEN_SHARE,
            )
        )

    def test_the_baselines_skip_exactly_when_gauge_would_at_every_kept_width(
        self,
    ):
        for name, rows, columns, classes, *ignored in MEASURED:
            price = pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).gauge()
            if price:
                assert price <= 30 * fingerprint.SHARE + 1e-9, name
                continue
            ways = classes if classes >= 2 else 1
            widest = math.ceil(pricing.KEPT * columns)
            for width in (widest, columns):
                afforded = fingerprint.Shape.affordable(
                    width, ways, 30 * fingerprint.SHARE
                ).rows
                assert afforded < min(fingerprint.MIN_DIFFICULTY_ROWS, rows), (
                    name
                )

    def test_preparation_is_smaller_where_its_parts_surely_stop(self):
        rows, columns, classes = WIDE["internet_advertisements"]
        capped = (
            pricing.Price(rows=rows, columns=columns).rest()
            + min(
                planning.Shape(
                    rows=rows, columns=columns, classes=classes
                ).bound(),
                30 * SCREEN_SHARE,
            )
            + min(
                fingerprint.Shape(
                    rows=rows, columns=columns, classes=classes
                ).cost(),
                30 * fingerprint.SHARE,
            )
            + pricing.Price(
                rows=rows, columns=columns, classes=classes, budget=30
            ).noise()
        )
        assert pricing.Price.estimate(rows, columns, classes, 30) < capped

    @pytest.mark.parametrize(
        "name",
        [
            "fabert",
            "gina",
            "internet_advertisements",
            pytest.param("bioresponse", marks=UNMET),
        ],
    )
    def test_an_in_envelope_wide_table_is_admitted_at_thirty_seconds(
        self, name
    ):
        rows, columns, classes = WIDE[name]
        reserve = budget.Reserve(30)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        reserve.admit()
        assert reserve.minimum() <= 30
        assert (
            pricing.Price.estimate(rows, columns, classes, 30)
            + budget.Shape(rows=rows, columns=columns).cheapest()
            + reserve.total
            <= 30 + 1e-9
        )

    @pytest.mark.parametrize(
        ("rows", "columns", "classes", "seconds"),
        [(3153, 970, 2, 10), (1500, 10000, 50, 30), (200, 4, 2, 1)],
    )
    def test_an_infeasible_budget_is_still_refused(
        self, rows, columns, classes, seconds
    ):
        reserve = budget.Reserve(seconds)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        with pytest.raises(
            errors.BlockedError, match="smallest budget"
        ) as caught:
            reserve.admit()
        smallest = caught.value.details["smallest_budget_seconds"]
        assert smallest > seconds
        roomy = budget.Reserve(smallest)
        roomy.provision(rows, columns, classes, pricing.Price.estimate)
        roomy.admit()

    def test_the_elastic_parts_shrink_first_and_never_below_their_floor(self):
        rows, columns, classes = WIDE["gina"]
        tight = budget.Reserve(30)
        tight.provision(rows, columns, classes, pricing.Price.estimate)
        floor = budget.Shape(rows=rows, columns=columns, classes=classes).floor(
            30
        )
        full = budget.Shape(
            rows=rows, columns=columns, classes=classes
        ).reservation(30)
        for part, held in tight.parts.items():
            assert floor[part] - 1e-9 <= held <= full[part] + 1e-9
        roomy = budget.Reserve(600)
        roomy.provision(rows, columns, classes, pricing.Price.estimate)
        assert roomy.parts == pytest.approx(
            budget.Shape(
                rows=rows, columns=columns, classes=classes
            ).reservation(600)
        )

    def test_the_floor_keeps_only_the_work_that_cannot_stop_at_a_deadline(self):
        rows, columns, classes = WIDE["gina"]
        floor = budget.Shape(rows=rows, columns=columns, classes=classes).floor(
            30
        )
        tested = round(budget.TEST_SHARE * rows)
        assert floor["diagnostics"] == pytest.approx(
            budget.Shape(
                rows=tested, columns=columns, classes=classes
            ).bootstrap(budget.RESAMPLES_MIN)
            + budget.OTHER_DIAGNOSTIC_SECONDS
        )
        assert floor["refit"] == pytest.approx(budget.REFIT_SHARE * 30)
        assert floor["package"] == pytest.approx(budget.PACKAGE_SHARE * 30)

    @staticmethod
    def live():
        """The catalog tasks whose source custody seals for stage D today."""
        sealed = custody.sealed()
        return {
            name
            for name, task in roster.catalog().items()
            if custody.identify(task) in sealed
        }

    def test_withhold_keeps_the_sealed_acceptance_tasks_out(self, monkeypatch):
        names = list(roster.catalog())
        sealed = self.live()
        assert sealed
        allowed, held = refusal.withhold(names)
        assert set(held) == sealed
        assert allowed == [n for n in names if n not in sealed]
        assert refusal.withhold(names, opened=True) == (names, [])
        assert refusal.withhold(["no_such_task"]) == (["no_such_task"], [])

    def test_withhold_reads_the_seal_not_the_stored_record(self):
        # A stored record that lags the catalogs (or is missing) must not let
        # a task custody seals today run before stage D.
        ignored, held = refusal.withhold(list(roster.catalog()))
        assert set(held) == self.live()

    def test_measure_never_launches_an_acceptance_task(self, monkeypatch):
        sealed = self.live()
        assert sealed
        launched = []

        def launch(name, folder, seconds, opened=False):
            launched.append(name)
            return {"name": name, "outcome": "model"}

        monkeypatch.setattr(trial, "launch", launch)
        document = refusal.measure(seconds=1e6, parallel=8, budget=30)

        assert not sealed & set(launched)
        assert set(document["sealed"]) == sealed
        assert not sealed & set(document["not_run"])
        assert document["settings"]["acceptance"] == "sealed"

    def test_a_single_acceptance_task_run_is_refused(self, tmp_path):
        name = min(self.live())
        with pytest.raises(errors.InputError, match="sealed"):
            refusal.main(["--task", name, "--out", str(tmp_path / "r.json")])

    def test_the_budget_docs_state_the_table_counts_of_the_code(self):
        # `tables()` leaves out every table custody seals for stage D, so the
        # counts the docs state are those left of each source.
        tasks_count = sum(len(ids) for ids in quality.TASKS.values())
        extra = len(openml.EXTRA)
        found = benchmarks.evidence.budget.tables()
        total = len(found)
        kept = {
            s: sum(t[0] == s for t in found) for s in ("quality", "refusal")
        }
        assert total == kept["quality"] + kept["refusal"]
        assert kept["quality"] <= tasks_count and kept["refusal"] <= extra
        sealed = custody.sealed()
        assert not [
            t for t in found if benchmarks.evidence.budget.locate(*t) in sealed
        ]
        text = " ".join(benchmarks.evidence.budget.__doc__.split())
        assert (
            f"{kept['quality']} of {tasks_count} and {kept['refusal']} of "
            f"{extra}, {total} in all"
        ) in text
        source = " ".join(
            pathlib.Path(benchmarks.evidence.budget.__file__)
            .read_text(encoding="utf-8")
            .split()
        )
        alpha = acceptance.load()["alpha"].value
        least = acceptance.floor("budget_compliance_min").minimum(alpha)
        passes = math.ceil(least / total)
        assert (
            f"{total} ({kept['quality']} + {kept['refusal']}, the sealed tables "
            f"left out); the floor needs {least} runs, so ceil({least} / "
            f"{total}) = {passes} full passes"
        ) in source.replace("# ", "")
        assert passes <= benchmarks.evidence.budget.PASSES

    def test_settling_on_a_preparation_overrun_shrinks_only_the_elastic_parts(
        self,
    ):
        # What `Governor.skip` would call with the measured preparation (the
        # call is a shared edit to scmle/runtime/limits.py, not yet made).
        rows, columns, classes = WIDE["gina"]
        reserve = budget.Reserve(30)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        estimated = pricing.Price.estimate(rows, columns, classes, 30)
        planned = reserve.total
        least = sum(
            budget.Shape(rows=rows, columns=columns, classes=classes)
            .floor(30)
            .values()
        )
        room = (
            30
            - (estimated + 2.0)
            - budget.Shape(rows=rows, columns=columns).cheapest()
        )
        reserve.settle(estimated + 2.0)
        assert reserve.total == pytest.approx(min(planned, max(room, least)))
        assert reserve.total < planned
        reserve.settle(estimated + 30.0)
        assert reserve.total == pytest.approx(least)

    def test_the_retry_margin_is_the_upper_prediction_bound_of_a_rerun(self):
        # Two preparations of one table are two draws of the log ratio whose
        # spread the 35 measured tables give: their difference has standard
        # deviation s x sqrt(2), so the one-sided 1 - REST_ALPHA bound on how
        # much slower a retry prepares is exp(t x s x sqrt(2)).
        seconds = self.fit(MEASURED)[2]
        plain = numpy.array(
            [
                pricing.Price(rows=row[1], columns=row[2]).rest()
                / pricing.REST_MARGIN
                for row in MEASURED
            ]
        )
        logs = numpy.log(seconds / plain)
        bound = math.exp(
            stats.t.ppf(1 - budget.RETRY_ALPHA, len(logs) - 1)
            * logs.std(ddof=1)
            * math.sqrt(2)
        )
        assert budget.RETRY_ALPHA == pricing.REST_ALPHA
        assert bound == pytest.approx(budget.RETRY_MARGIN, rel=0.01)

    @pytest.mark.parametrize(
        ("rows", "columns", "classes", "seconds"),
        [
            (3153, 970, 2, 10),
            (1500, 10000, 50, 30),
            (200, 4, 2, 1),
            (500, 3, 2, 1),
        ],
    )
    def test_a_retry_at_the_suggested_budget_survives_a_slower_preparation(
        self, rows, columns, classes, seconds
    ):
        # A run whose preparation took longer than the budget allows suggests a
        # budget a retry preparing up to RETRY_MARGIN times slower still fits:
        # admitted, and with the trial window its first trial needs.
        reserve = budget.Reserve(seconds)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        measured = (
            pricing.Price.estimate(rows, columns, classes, seconds) + seconds
        )
        with pytest.raises(errors.BlockedError) as caught:
            reserve.admit(measured)
        suggested = caught.value.details["smallest_budget_seconds"]
        assert suggested == reserve.smallest(measured)
        for slower in (1.0, 1.2, budget.RETRY_MARGIN):
            retry = budget.Reserve(suggested)
            retry.provision(rows, columns, classes, pricing.Price.estimate)
            retry.admit(slower * measured)
            retry.settle(slower * measured)
            window = suggested - slower * measured - retry.total
            assert (
                window
                >= budget.Shape(rows=rows, columns=columns).cheapest() - 1e-9
            )

    def test_without_the_margin_a_slower_retry_is_refused_again(self):
        # The defect the margin removes: the least budget the measured
        # preparation fits in refuses a retry that prepares slower.
        rows, columns, classes = (500, 3, 2)
        reserve = budget.Reserve(1)
        reserve.provision(rows, columns, classes, pricing.Price.estimate)
        measured = 6.0
        plain = next(
            b
            for b in range(1, 100)
            if measured
            + budget.Shape(rows=rows, columns=columns).cheapest()
            + sum(
                budget.Shape(rows=rows, columns=columns, classes=classes)
                .floor(b)
                .values()
            )
            <= b
        )
        retry = budget.Reserve(plain)
        retry.provision(rows, columns, classes, pricing.Price.estimate)
        with pytest.raises(errors.BlockedError):
            retry.admit(budget.RETRY_MARGIN * measured)
        assert reserve.smallest(measured) > plain

    def test_the_margin_widens_the_suggestion_not_the_admission(self):
        rows, columns, classes = (500, 3, 2)
        measured = 6.0
        suggested = budget.Reserve(1)
        suggested.provision(rows, columns, classes, pricing.Price.estimate)
        least = next(
            b
            for b in range(1, 100)
            if measured
            + budget.Shape(rows=rows, columns=columns).cheapest()
            + sum(
                budget.Shape(rows=rows, columns=columns, classes=classes)
                .floor(b)
                .values()
            )
            <= b
        )
        assert least < suggested.smallest(measured)
        # Admission keeps the plain measurement: the least budget it fits in
        # is admitted though it is below the suggestion.
        tight = budget.Reserve(least)
        tight.provision(rows, columns, classes, pricing.Price.estimate)
        tight.admit(measured)
        # A suggestion from the estimate takes it as is: it is already an
        # upper prediction bound, and admission at it uses the same estimate.
        assert suggested.minimum() > 1
        roomy = budget.Reserve(suggested.smallest())
        roomy.provision(rows, columns, classes, pricing.Price.estimate)
        roomy.admit()
