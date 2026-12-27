"""Golden behaviour of the robustness checks and their reports."""

import types

import numpy
import pandas

from scmle.assurance.charter import contracts
from scmle.assurance.custody import sealed
from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import columns
from scmle.assurance.robustness import coverage
from scmle.assurance.robustness import forward
from scmle.assurance.robustness import html_report
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness import periods
from scmle.assurance.robustness import prefilter
from scmle.assurance.robustness import qualify
from scmle.assurance.robustness import report
from scmle.assurance.robustness import shift
from scmle.assurance.robustness.stability import assessment
from scmle.assurance.robustness.stability import estimation
from scmle.assurance.robustness.stability import permutation
from scmle.contracts import qualification

RICH = (
    contracts.Choice(
        name="imputation", options=("median", "complete_case"), default="median"
    ),
    contracts.Choice(
        name="outlier_rule",
        options=("none", "winsorize", "iqr_drop"),
        default="none",
    ),
    contracts.Choice(
        name="inclusion",
        options=("all", "first_half", "second_half"),
        default="all",
    ),
)
WALL = ("seconds",)


class World:
    """An exploration table, its outcome and a shifted reference."""

    @staticmethod
    def frame(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "g": rng.choice(["u", "v"], rows),
            }
        )
        frame.loc[::11, "a"] = numpy.nan
        codes = pandas.Series(
            frame["a"].fillna(0) * 0.8 + rng.normal(size=rows), name="y"
        )
        return frame, codes

    @staticmethod
    def reference(rows=200, seed=1, move=0.5):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "a": rng.normal(loc=move, size=rows),
                "b": rng.normal(size=rows),
                "g": rng.choice(["u", "v"], rows, p=[0.7, 0.3]),
            }
        )

    @staticmethod
    def timed(rows=240, seed=2):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "when": pandas.date_range("2024-01-01", periods=rows, freq="D"),
                "a": numpy.r_[
                    rng.normal(size=rows // 2),
                    rng.normal(loc=1.0, size=rows // 2),
                ],
                "b": rng.normal(size=rows),
            }
        )


class TestMultiverse:
    def test_sweep(self, golden, tmp_path):
        grid = multiverse.universe(RICH, 1, max_specs=6)
        full = multiverse.universe(RICH, 1)
        memo = multiverse.Memo()

        def evaluate(spec):
            return {"effect": float(len(spec.sha256) + len(spec.values))}

        ran = multiverse.sweep(
            grid, evaluate, finding="a", seed=1, cache=memo, clock=lambda: 0.0
        )
        again = multiverse.sweep(
            grid, evaluate, finding="a", seed=1, cache=memo, clock=lambda: 0.0
        )
        path = tmp_path / "memo.json"
        memo.save(path)
        spec = grid.specs[0]
        golden.check(
            "robustness_multiverse",
            {
                "digest": multiverse.digest({"a": [1, 2]}),
                "fingerprint": multiverse.fingerprint(RICH),
                "downgrade": [
                    multiverse.downgrade(
                        "x", "x", qualification.Tier.CONFIRMED
                    ),
                    multiverse.downgrade(
                        "x", "y", qualification.Tier.CONFIRMED
                    ),
                ],
                "grid": grid,
                "default": grid.default,
                "full": [full.total, full.subset, len(full.specs)],
                "spec": [spec.sha256, spec.encode()],
                "sweep": ran,
                "again": again,
                "memo_key": multiverse.Memo.key("a", spec, 1),
                "memo_get": [memo.get("a", spec, 1), memo.get("b", spec, 1)],
                "memo_load": multiverse.Memo.load(path).get("a", spec, 1),
            },
            masked=WALL,
        )


class TestStability:
    def test_assess(self, golden):
        frame, codes = World.frame()
        x = frame["a"].to_numpy()
        y = codes.to_numpy()
        grid = multiverse.universe(RICH, 1)
        actionable = estimation.actionable(RICH)
        found = assessment.assess(
            "a",
            x,
            y,
            grid,
            1,
            bootstrap=50,
            curve_permutations=20,
            clock=lambda: 0.0,
        )
        rng = numpy.random.default_rng(0)
        variants = [
            estimation.Variant("s1", {"imputation": "median"}, 0.3, 0.1, 0.5),
            estimation.Variant(
                "s2", {"imputation": "complete_case"}, 0.25, -0.05, 0.55
            ),
            estimation.Variant(
                "s3", {"imputation": "median"}, None, None, None
            ),
        ]
        golden.check(
            "robustness_stability",
            {
                "actionable": actionable,
                "prepare": estimation.prepare(
                    x[:20], y[:20], numpy.arange(20), 20, grid.specs[1]
                ),
                "rankcorr": estimation.rankcorr(
                    numpy.arange(10.0), numpy.arange(10.0) ** 2
                ),
                "resample": [
                    estimation.resample(10, None, rng),
                    estimation.resample(10, numpy.arange(10) % 2, rng),
                ],
                "estimate": estimation.estimate(
                    x, y, grid.specs[0], 1, "a", None, 50
                ),
                "verdict": [
                    estimation.verdict(variants, 0.3, estimation.Thresholds()),
                    estimation.verdict(
                        variants[:1], None, estimation.Thresholds()
                    ),
                ],
                "conclusive": [v.conclusive for v in variants],
                "attribution": estimation.attribution(variants),
                "thresholds": estimation.Thresholds().encode(),
                "summarize": permutation.summarize(x, y, grid),
                "specify": permutation.specify(
                    x, y, grid, 1, "a", permutations=20
                ),
                "assess": found,
                "to_dict": found.encode(),
                "adjudication": assessment.adjudication(certificates.Store()),
                "fingerprint_shape": len(assessment.fingerprint()),
            },
            masked=WALL,
        )


class TestShift:
    def test_drift(self, golden):
        frame = World.frame()[0]
        reference = World.reference()
        rng = numpy.random.default_rng(3)
        both = shift.pool(frame, reference)
        design = shift.embed(both, len(frame))
        kernel = shift.gaussian(design[:20], shift.sigma(design[:20]))
        found = shift.assess(frame, reference, 1, permutations=19)
        golden.check(
            "robustness_shift",
            {
                "rank": [
                    shift.rank(0.9, numpy.array([0.1, 0.5, 0.95])),
                    shift.rank(0.0, numpy.zeros(3)),
                ],
                "delong": shift.delong(
                    numpy.linspace(0, 1, 20), numpy.arange(20) % 2 == 0
                ),
                "pool": both.iloc[[0, 1, 200, 201]],
                "holdout": shift.holdout(numpy.arange(20) % 2 == 0, rng),
                "decide": {
                    f"{r}_{d.value}_{g.value}": shift.decide(r, d, g)
                    for r in (True, False)
                    for d in qualification.Decision
                    for g in certificates.Authority
                },
                "shuffle": shift.shuffle(
                    numpy.arange(10) % 2,
                    None,
                    numpy.linspace(0, 1, 10),
                    numpy.random.default_rng(1),
                    5,
                ),
                "c2st": shift.c2st(frame, reference, 1, permutations=19),
                "align": golden.outcome(shift.align, frame, reference[["a"]]),
                "embed": design[:3],
                "sigma": shift.sigma(design[:20]),
                "gaussian": kernel[:2],
                "mmds": shift.mmds(kernel, numpy.arange(20) < 10),
                "permute": shift.permute(
                    kernel,
                    numpy.arange(20) < 10,
                    None,
                    numpy.random.default_rng(2),
                    5,
                ),
                "distinguish": shift.distinguish(
                    frame, reference, 1, permutations=19
                ),
                "contrast": [
                    columns.Drift.contrast(frame["a"], reference["a"]),
                    columns.Drift.contrast(frame["g"], reference["g"]),
                ],
                "compare": columns.Drift.compare(frame, reference, shift.ALPHA),
                "unverifiable": shift.unverifiable("no reference"),
                "assess": found,
                "to_dict": found.encode(),
                "assess_none": shift.assess(frame, None, 1).encode(),
                "fingerprint_shape": len(shift.fingerprint()),
            },
        )


class TestCoveragePeriods:
    def test_periods(self, golden):
        frame = World.frame()[0]
        timed = World.timed()
        tested = [
            columns.Drift.compare(
                timed.iloc[:120][["a", "b"]],
                timed.iloc[120:][["a", "b"]],
                shift.ALPHA,
            )
        ]
        golden.check(
            "robustness_periods",
            {
                "shares": coverage.shares(frame["g"]),
                "represent": [
                    coverage.represent(frame["g"], None),
                    coverage.represent(frame["g"], {"u": 0.7, "v": 0.3}),
                ],
                "represent_bad": golden.outcome(
                    coverage.represent, frame["g"], None, alpha=1.0
                ),
                "count": [periods.count(n) for n in (10, 100, 1000)],
                "order": periods.order(pandas.Series([3, 1, 2])),
                "unverifiable": periods.unverifiable("no time", None),
                "adjust": periods.adjust(tested, 0.05),
                "check": [
                    periods.check(timed, "when", ["a", "b"]),
                    periods.check(timed, None, ["a"]),
                    periods.check(timed, "nope", ["a"]),
                ],
                "assess": periods.assess(timed, "when", ["a", "b"]),
                "assess_none": periods.assess(timed, None, ["a"]).encode(),
            },
        )


class TestForward:
    def test_check(self, golden):
        rng = numpy.random.default_rng(0)
        rows = 200
        x = rng.normal(size=rows)
        held = pandas.DataFrame({"f": x, "g": rng.normal(size=rows)})
        target = pandas.Series(0.8 * x + rng.normal(size=rows), name="y")
        vault = sealed.Vault(sealed.Journal(), process=False)
        held = vault.seal("final_test", held, target, tuple(range(rows)))

        def encode(series):
            return series.to_numpy(dtype=float)

        result = forward.check(
            held,
            {"f": 0.5, "g": 0.0, "gone": 0.3},
            encode,
            temporal=True,
            seed=0,
            bootstrap=50,
        )
        try:
            golden.check(
                "robustness_forward",
                {
                    "skipped": forward.skipped("not temporal"),
                    "verdict": [
                        forward.verdict(0.5, 0.2, 0.8),
                        forward.verdict(0.5, -0.8, -0.2),
                        forward.verdict(0.5, -0.1, 0.4),
                    ],
                    "evaluate": forward.evaluate(
                        "f", 0.5, x, target.to_numpy(), 0, 50
                    ),
                    "check": result,
                    "to_dict": result.encode(),
                    "not_temporal": forward.check(
                        held, {"f": 0.5}, encode, temporal=False, seed=0
                    ),
                    "no_source": forward.check(
                        None, {"f": 0.5}, encode, temporal=True, seed=0
                    ),
                    "opens": [e["event"] for e in vault.log.entries],
                },
            )
        finally:
            vault.close()


class TestQualify:
    def test_run(self, golden, tmp_path):
        frame, codes = World.frame()
        reference = World.reference()
        found = qualify.run(
            frame,
            codes,
            survivors=["a", "b"],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            candidates=["a", "b", "g"],
            reference=reference,
            sensitive=["g"],
            directory=tmp_path,
        )
        bare = qualify.run(
            frame,
            codes,
            survivors=[],
            multiclass=False,
            choices=RICH[:1],
            seed=1,
            permutations=20,
            directory=tmp_path,
        )
        stability = report.stability_report(found, "note")
        drift = report.report(found)
        grid = multiverse.universe(RICH, 1)
        golden.check(
            "robustness_qualify",
            {
                "run": found,
                "fragile": found.fragile,
                "bare": bare,
                "stability_report": stability,
                "report": drift,
                "validate": [
                    golden.outcome(report.validate, stability),
                    golden.outcome(report.validate, drift),
                    golden.outcome(report.validate, {"x": 1}),
                ],
                "conform": [
                    golden.outcome(report.conform, stability),
                    golden.outcome(report.conform, {}),
                ],
                "require": golden.outcome(
                    report.require, {"a": 1}, ("a", "b"), "doc"
                ),
                "periodic": golden.outcome(report.periodic, {"status": "pass"}),
                "authorize": [
                    qualify.authorize(None, estimation.Thresholds()),
                    qualify.authorize(
                        certificates.Store(), estimation.Thresholds(0.9)
                    ),
                ],
                "triage": [
                    qualify.triage(False, ["a"], grid, ()),
                    qualify.triage(True, ["a"], grid, ("n",)),
                    qualify.triage(False, [], grid, ()),
                ],
                "compare": qualify.compare(
                    frame,
                    ["a", "b", "g"],
                    reference,
                    1,
                    20,
                    certificates.Store(),
                ),
                "represent": qualify.represent(frame, reference, ["g"]),
                "shifts": prefilter.shifts(found.shift, len(frame), 1),
                "gather": prefilter.gather(found, len(frame), 1),
            },
            masked=WALL,
        )

    def test_render(self, golden, tmp_path):
        frame, codes = World.frame()
        found = qualify.run(
            frame,
            codes,
            survivors=["a"],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            candidates=["a", "b"],
            reference=World.reference(),
            directory=tmp_path,
        )
        stability = report.stability_report(found)
        drift = report.report(found)
        page = html_report.render(stability, drift)
        specs = (
            stability["findings"][0]["specs"] if stability["findings"] else []
        )
        golden.check(
            "robustness_html",
            {
                "esc": html_report.esc("<a & 'b'>"),
                "curve": html_report.curve(specs),
                "section": html_report.section(stability),
                "depict": html_report.depict(drift),
                "render": page,
            },
            masked=WALL,
        )


class TestPrefilter:
    def test_withdraw(self, golden, tmp_path):
        frame, codes = World.frame()

        def compute(columns):
            return qualify.run(
                frame,
                codes,
                survivors=list(columns),
                multiclass=False,
                choices=RICH,
                seed=1,
                permutations=20,
                directory=tmp_path,
            )

        survivors = [
            types.SimpleNamespace(
                identifier="h1", spec=types.SimpleNamespace(column="a")
            ),
            types.SimpleNamespace(
                identifier="h2", spec=types.SimpleNamespace(column=None)
            ),
        ]
        stage = prefilter.Prefilter(compute, True, len(frame), 1)
        golden.check(
            "robustness_prefilter",
            {
                "withdrawal": stage(survivors),
                "applied": stage.applied,
                "note": stage.note,
            },
            masked=WALL,
        )
