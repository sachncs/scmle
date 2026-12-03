"""C14 refuses only when it should: preparation, reserve, seal and leaks."""

import json
import math
import pathlib

import numpy
import pandas
import pytest
from scipy import stats

from benchmarks import acceptance
from benchmarks.evidence import budget as compliance
from benchmarks.evidence import quality
from benchmarks.evidence import refusal
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.pipeline import profiler
from scmle.runtime import budget
from scmle.security import leaks

# Uncapped preparation (`profiler.rest`) of the development-split real
# tables of C14 (custody's `development`, which decides nothing), measured
# 2026-12-02: wall seconds from `Project(...)` to the training stage less
# the leakage screen, the difficulty baselines and the label-noise check
# (each timed by wrapping it), at a 120 s budget, OMP_NUM_THREADS=1, four
# runs at a time (C14's `PARALLEL`) at load average 21-25; the shape as the
# reservation stage sees it (labelled rows, feature columns). Rows: (table,
# rows, columns, wall seconds).
DEVELOPMENT = (
    ("cnae_9", 1080, 856, 2.86),
    ("har", 4000, 561, 6.08),
    ("micro_mass", 571, 1300, 4.50),
    ("madelon", 2600, 500, 3.74),
    ("arcene", 100, 10000, 39.72),
    ("semeion", 1593, 256, 1.72),
    ("madeline", 3140, 259, 2.65),
    ("volkert", 4000, 180, 2.51),
    ("nomao", 4000, 118, 1.83),
    ("spambase", 4000, 57, 1.60),
    ("miniboone", 4000, 50, 1.69),
    ("adult", 4000, 14, 1.57),
    ("airlines", 4000, 7, 1.35),
    ("digits", 1797, 64, 1.31),
    ("first_order_theorem_proving", 4000, 51, 2.24),
    ("gesturephasesegmentationprocessed", 4000, 32, 1.47),
    ("pendigits", 4000, 16, 1.26),
    ("house_prices_nominal", 1460, 79, 1.57),
    ("topo_2_1", 4000, 266, 1.92),
    ("yprop_4_1", 4000, 251, 1.68),
    ("segment", 2310, 19, 1.23),
    ("space_ga", 3107, 6, 1.85),
    ("grid_stability", 4000, 12, 1.23),
    ("ionosphere", 351, 34, 1.31),
    ("analcatdata_authorship", 841, 70, 1.49),
    ("eucalyptus", 736, 19, 1.36),
    ("kc2", 522, 21, 1.29),
    ("wine_red_quality", 1599, 11, 1.76),
    ("pc1", 1109, 21, 1.25),
    ("health_insurance", 4000, 11, 1.25),
)
# The same measurement on the wide validation tables, never fitted on:
# (rows, columns, CPU seconds, wall seconds). The fitted bound falls short
# of the wall seconds of gina (6.67 < 7.03), fabert (6.09 < 6.43), isolet
# (5.17 < 7.31) and Internet-Advertisements (9.55 < 11.04), and is 1.7
# times Bioresponse's (10.86 > 6.45); this records them rather than
# dropping them.
CHECKED = {
    "bioresponse": (3751, 1776, 5.29, 6.45),
    "gina": (3153, 970, 5.77, 7.03),
    "fabert": (4000, 800, 4.64, 6.43),
    "isolet": (4000, 617, 6.02, 7.31),
    "internet_advertisements": (3279, 1558, 10.04, 11.04),
}
# The wide validation tables C14 refused at 30 s, as the reservation stage
# sees them: (rows, columns, classes).
WIDE = {
    "gina": (3153, 970, 2),
    "bioresponse": (3751, 1776, 2),
    "internet_advertisements": (3279, 1558, 2),
    "fabert": (4000, 800, 7),
}


def portrait(frame):
    spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
    manifest = tabular.manifested(frame, "y")
    return profiler.Profiler(spec).profile(
        frame, manifest, tasks.Task.BINARY, 0.0
    )


def test_the_profile_withholds_levels_rarer_than_the_anonymity_floor():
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

    statistics = portrait(frame).statistics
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


def fit(table):
    design = numpy.array(
        [[1.0, r, c, r * c] for _, r, c, _ in table], dtype=float
    )
    seconds = numpy.array([s for *_, s in table])
    weights = 1.0 / seconds
    found, *_ = numpy.linalg.lstsq(
        design * weights[:, None], seconds * weights, rcond=None
    )
    return found, design, seconds


def test_the_rest_coefficients_are_the_relative_least_squares_fit():
    found, *_ = fit(DEVELOPMENT)
    stated = (
        profiler.REST_BASE,
        profiler.REST_ROW,
        profiler.REST_COLUMN,
        profiler.REST_CELL,
    )
    for value, coefficient in zip(found, stated, strict=True):
        assert coefficient == pytest.approx(max(value, 0.0), rel=0.1, abs=1e-7)


def test_the_rest_margin_is_the_upper_prediction_bound_of_the_ratios():
    seconds = fit(DEVELOPMENT)[2]
    plain = numpy.array(
        [
            profiler.rest(r, c) / profiler.REST_MARGIN
            for _, r, c, _ in DEVELOPMENT
        ]
    )
    logs = numpy.log(seconds / plain)
    n = len(logs)
    bound = math.exp(
        logs.mean()
        + stats.t.ppf(1 - profiler.REST_ALPHA, n - 1)
        * logs.std(ddof=1)
        * math.sqrt(1 + 1 / n)
    )
    assert bound == pytest.approx(profiler.REST_MARGIN, rel=0.05)


def test_the_rest_bounds_every_measured_development_table_but_few():
    # The bound is a 1 - REST_ALPHA prediction bound, not a maximum: report
    # the misses rather than narrow the set.
    missed = [t for t, r, c, s in DEVELOPMENT if profiler.rest(r, c) < s]
    assert len(missed) <= math.ceil(profiler.REST_ALPHA * len(DEVELOPMENT))


def test_the_rest_misses_on_wide_validation_tables_are_the_recorded_ones():
    missed = sorted(
        n
        for n, (r, c, _, wall) in CHECKED.items()
        if profiler.rest(r, c) < wall
    )
    assert missed == ["fabert", "gina", "internet_advertisements", "isolet"]


# Still refused at 30 s: the minimum run of Bioresponse (33.0 s) and
# Internet-Advertisements (30.4 s) exceeds the budget. For
# Internet-Advertisements the measurement agrees (11.0 wall s of uncapped
# preparation against a 9.6 s bound, 35.5 s of whole preparation at a
# 120 s budget). For Bioresponse it does not: the bound over-prices a
# numeric-only table (6.5 s measured, 10.9 s bound), which the estimate
# cannot tell apart without the column types it is not given. Strict, so
# a fix shows.
UNMET = pytest.mark.xfail(
    strict=True, raises=errors.BlockedError, reason="estimate exceeds 30 s"
)


@pytest.mark.parametrize(
    "name",
    [
        "fabert",
        "gina",
        pytest.param("bioresponse", marks=UNMET),
        pytest.param("internet_advertisements", marks=UNMET),
    ],
)
def test_an_in_envelope_wide_table_is_admitted_at_thirty_seconds(name):
    rows, columns, classes = WIDE[name]
    reserve = budget.Reserve(30)
    reserve.provision(rows, columns, classes, profiler.estimate)
    reserve.admit()
    assert reserve.minimum() <= 30
    assert (
        profiler.estimate(rows, columns, classes, 30)
        + budget.cheapest(rows, columns)
        + reserve.total
        <= 30 + 1e-9
    )


@pytest.mark.parametrize(
    ("rows", "columns", "classes", "seconds"),
    [(3153, 970, 2, 10), (1500, 10000, 50, 30), (200, 4, 2, 1)],
)
def test_an_infeasible_budget_is_still_refused(rows, columns, classes, seconds):
    reserve = budget.Reserve(seconds)
    reserve.provision(rows, columns, classes, profiler.estimate)
    with pytest.raises(errors.BlockedError, match="smallest budget") as caught:
        reserve.admit()
    smallest = caught.value.details["smallest_budget_seconds"]
    assert smallest > seconds
    roomy = budget.Reserve(smallest)
    roomy.provision(rows, columns, classes, profiler.estimate)
    roomy.admit()


def test_the_elastic_parts_shrink_first_and_never_below_their_floor():
    rows, columns, classes = WIDE["gina"]
    tight = budget.Reserve(30)
    tight.provision(rows, columns, classes, profiler.estimate)
    floor = budget.floor(rows, columns, classes, 30)
    full = budget.reservation(rows, columns, classes, 30)
    for part, held in tight.parts.items():
        assert floor[part] - 1e-9 <= held <= full[part] + 1e-9
    roomy = budget.Reserve(600)
    roomy.provision(rows, columns, classes, profiler.estimate)
    assert roomy.parts == pytest.approx(
        budget.reservation(rows, columns, classes, 600)
    )


def test_the_floor_keeps_only_the_work_that_cannot_stop_at_a_deadline():
    rows, columns, classes = WIDE["gina"]
    floor = budget.floor(rows, columns, classes, 30)
    tested = round(budget.TEST_SHARE * rows)
    assert floor["diagnostics"] == pytest.approx(
        budget.bootstrap(tested, columns, classes, budget.RESAMPLES_MIN)
        + budget.OTHER_DIAGNOSTIC_SECONDS
    )
    assert floor["refit"] == pytest.approx(budget.REFIT_SHARE * 30)
    assert floor["package"] == pytest.approx(budget.PACKAGE_SHARE * 30)


def test_withhold_keeps_the_sealed_acceptance_tasks_out(monkeypatch):
    monkeypatch.setattr(
        refusal,
        "splits",
        lambda: {"a": "validation", "b": "acceptance", "c": "development"},
    )
    assert refusal.withhold(["a", "b", "c", "d"]) == (["a", "c", "d"], ["b"])
    assert refusal.withhold(["a", "b"], opened=True) == (["a", "b"], [])


def test_measure_never_launches_an_acceptance_task(monkeypatch):
    catalog = refusal.catalog()
    placed = refusal.splits()
    sealed = {n for n in catalog if placed.get(n) == "acceptance"}
    assert sealed
    launched = []

    def launch(name, folder, seconds, opened=False):
        launched.append(name)
        return {"name": name, "outcome": "model"}

    monkeypatch.setattr(refusal, "launch", launch)
    document = refusal.measure(seconds=1e6, parallel=8, budget=30)

    assert not sealed & set(launched)
    assert set(document["sealed"]) == sealed
    assert not sealed & set(document["not_run"])
    assert document["settings"]["acceptance"] == "sealed"


def test_a_single_acceptance_task_run_is_refused(tmp_path):
    placed = refusal.splits()
    name = next(n for n, s in placed.items() if s == "acceptance")
    with pytest.raises(errors.InputError, match="sealed"):
        refusal.main(["--task", name, "--out", str(tmp_path / "r.json")])


def test_the_budget_docs_state_the_table_counts_of_the_code():
    tasks_count = sum(len(ids) for ids in quality.TASKS.values())
    extra = len(refusal.EXTRA)
    total = len(compliance.tables())
    assert total == tasks_count + extra
    text = " ".join(compliance.__doc__.split())
    assert f"{tasks_count} and {extra}, {total} in all" in text
    source = " ".join(
        pathlib.Path(compliance.__file__).read_text(encoding="utf-8").split()
    )
    alpha = acceptance.load()["alpha"].value
    least = acceptance.floor("budget_compliance_min").minimum(alpha)
    passes = math.ceil(least / total)
    assert (
        f"{total} ({tasks_count} + {extra}); the floor needs {least} runs, "
        f"so ceil({least} / {total}) = {passes} full passes"
    ) in source.replace("# ", "")


def test_settling_on_a_preparation_overrun_shrinks_only_the_elastic_parts():
    # What `Governor.skip` would call with the measured preparation (the
    # call is a shared edit to scmle/runtime/limits.py, not yet made).
    rows, columns, classes = WIDE["gina"]
    reserve = budget.Reserve(30)
    reserve.provision(rows, columns, classes, profiler.estimate)
    estimated = profiler.estimate(rows, columns, classes, 30)
    planned = reserve.total
    least = sum(budget.floor(rows, columns, classes, 30).values())
    room = 30 - (estimated + 2.0) - budget.cheapest(rows, columns)
    reserve.settle(estimated + 2.0)
    assert reserve.total == pytest.approx(min(planned, max(room, least)))
    assert reserve.total < planned
    reserve.settle(estimated + 30.0)
    assert reserve.total == pytest.approx(least)
