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
from scmle.assurance.robustness.stability import preparation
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
        grid = multiverse.Grid.universe(RICH, 1, limit=6)
        full = multiverse.Grid.universe(RICH, 1)
        memo = multiverse.Memo()

        def evaluate(spec):
            return {"effect": float(len(spec.sha256) + len(spec.values))}

        ran = multiverse.Sweep.run(
            grid, evaluate, finding="a", seed=1, cache=memo, clock=lambda: 0.0
        )
        again = multiverse.Sweep.run(
            grid, evaluate, finding="a", seed=1, cache=memo, clock=lambda: 0.0
        )
        path = tmp_path / "memo.json"
        memo.save(path)
        spec = grid.specs[0]
        golden.check(
            "robustness_multiverse",
            {
                "digest": multiverse.Specification.digest({"a": [1, 2]}),
                "fingerprint": multiverse.Grid.fingerprint(RICH),
                "downgrade": [
                    multiverse.Grid(
                        specs=(), total=0, digest="x", subset=False
                    ).downgrade("x", qualification.Tier.CONFIRMED),
                    multiverse.Grid(
                        specs=(), total=0, digest="x", subset=False
                    ).downgrade("y", qualification.Tier.CONFIRMED),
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
        grid = multiverse.Grid.universe(RICH, 1)
        actionable = preparation.Step.actionable(RICH)
        found = assessment.Assessment(
            name="a",
            values=x,
            codes=y,
            grid=grid,
            seed=1,
            bootstrap=50,
            permutations=20,
        ).run(clock=lambda: 0.0)
        rng = numpy.random.default_rng(0)
        whole = preparation.Pair.whole(x, y)
        prepared = preparation.Pair.whole(x[:20], y[:20]).prepare(grid.specs[1])
        ten = preparation.Pair.whole(numpy.zeros(10), numpy.zeros(10))
        variants = [
            estimation.Variant(
                sha256="s1",
                choices={"imputation": "median"},
                effect=0.3,
                low=0.1,
                high=0.5,
            ),
            estimation.Variant(
                sha256="s2",
                choices={"imputation": "complete_case"},
                effect=0.25,
                low=-0.05,
                high=0.55,
            ),
            estimation.Variant(
                sha256="s3",
                choices={"imputation": "median"},
                effect=None,
                low=None,
                high=None,
            ),
        ]
        golden.check(
            "robustness_stability",
            {
                "actionable": actionable,
                "prepare": (prepared.feature, prepared.target),
                "rankcorr": preparation.Pair.whole(
                    numpy.arange(10.0), numpy.arange(10.0) ** 2
                ).rankcorr(),
                "resample": [
                    ten.resample(None, rng).positions,
                    ten.resample(numpy.arange(10) % 2, rng).positions,
                ],
                "estimate": whole.estimate(grid.specs[0], 1, "a", None, 50),
                "verdict": [
                    estimation.Estimates(variants=variants).verdict(
                        0.3, estimation.Thresholds()
                    ),
                    estimation.Estimates(variants=variants[:1]).verdict(
                        None, estimation.Thresholds()
                    ),
                ],
                "conclusive": [v.conclusive for v in variants],
                "attribution": estimation.Estimates(
                    variants=variants
                ).attribution(),
                "thresholds": estimation.Thresholds().encode(),
                "summarize": permutation.Curve.summarize(whole, grid),
                "specify": permutation.Curve.specify(
                    whole, grid, 1, "a", permutations=20
                ),
                "assess": found,
                "to_dict": found.encode(),
                "adjudication": assessment.Assessment.adjudication(
                    certificates.Store()
                ),
                "fingerprint_shape": len(assessment.Assessment.fingerprint()),
            },
            masked=WALL,
        )


class TestShift:
    def test_drift(self, golden):
        frame = World.frame()[0]
        reference = World.reference()
        rng = numpy.random.default_rng(3)
        both = shift.Classifier.pool(frame, reference)
        design = shift.Kernel.embed(both, len(frame))
        kernel = shift.Kernel.gaussian(
            design[:20], shift.Kernel.sigma(design[:20])
        )
        found = shift.Shift.assess(frame, reference, 1, permutations=19)
        golden.check(
            "robustness_shift",
            {
                "rank": [
                    shift.Comparison.rank(0.9, numpy.array([0.1, 0.5, 0.95])),
                    shift.Comparison.rank(0.0, numpy.zeros(3)),
                ],
                "delong": shift.Classifier.delong(
                    numpy.linspace(0, 1, 20), numpy.arange(20) % 2 == 0
                ),
                "pool": both.iloc[[0, 1, 200, 201]],
                "holdout": shift.Classifier.holdout(
                    numpy.arange(20) % 2 == 0, rng
                ),
                "decide": {
                    f"{r}_{d.value}_{g.value}": shift.Classifier(
                        seed=0, action=d, gate=g
                    ).decide(r)
                    for r in (True, False)
                    for d in qualification.Decision
                    for g in certificates.Authority
                },
                "shuffle": shift.Classifier(seed=0, permutations=5).shuffle(
                    numpy.arange(10) % 2,
                    None,
                    numpy.linspace(0, 1, 10),
                    numpy.random.default_rng(1),
                ),
                "c2st": shift.Classifier(seed=1, permutations=19).test(
                    frame, reference
                ),
                "align": golden.outcome(
                    shift.Comparison.align, frame, reference[["a"]]
                ),
                "embed": design[:3],
                "sigma": shift.Kernel.sigma(design[:20]),
                "gaussian": kernel[:2],
                "mmds": shift.Kernel.mmds(kernel, numpy.arange(20) < 10),
                "permute": shift.Kernel(seed=0, permutations=5).permute(
                    kernel,
                    numpy.arange(20) < 10,
                    None,
                    numpy.random.default_rng(2),
                ),
                "distinguish": shift.Kernel(seed=1, permutations=19).test(
                    frame, reference
                ),
                "contrast": [
                    columns.Drift.contrast(frame["a"], reference["a"]),
                    columns.Drift.contrast(frame["g"], reference["g"]),
                ],
                "compare": columns.Drift.compare(frame, reference, shift.ALPHA),
                "unverifiable": shift.Shift.unverifiable("no reference"),
                "assess": found,
                "to_dict": found.encode(),
                "assess_none": shift.Shift.assess(frame, None, 1).encode(),
                "fingerprint_shape": len(shift.Comparison.fingerprint()),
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
                "shares": coverage.Cell.shares(frame["g"]),
                "represent": [
                    coverage.Cell.represent(frame["g"], None),
                    coverage.Cell.represent(frame["g"], {"u": 0.7, "v": 0.3}),
                ],
                "represent_bad": golden.outcome(
                    coverage.Cell.represent, frame["g"], None, alpha=1.0
                ),
                "count": [periods.Periods.count(n) for n in (10, 100, 1000)],
                "order": periods.Periods.order(pandas.Series([3, 1, 2])),
                "unverifiable": periods.Periods.unverifiable("no time", None),
                "adjust": periods.Periods.adjust(tested, 0.05),
                "check": [
                    periods.Periods.check(timed, "when", ["a", "b"]),
                    periods.Periods.check(timed, None, ["a"]),
                    periods.Periods.check(timed, "nope", ["a"]),
                ],
                "assess": periods.Periods.assess(timed, "when", ["a", "b"]),
                "assess_none": periods.Periods.assess(
                    timed, None, ["a"]
                ).encode(),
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

        result = forward.Forward.check(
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
                    "skipped": forward.Forward.skip("not temporal"),
                    "verdict": [
                        forward.Finding.verdict(0.5, 0.2, 0.8),
                        forward.Finding.verdict(0.5, -0.8, -0.2),
                        forward.Finding.verdict(0.5, -0.1, 0.4),
                    ],
                    "evaluate": forward.Finding.evaluate(
                        "f", 0.5, x, target.to_numpy(), 0, 50
                    ),
                    "check": result,
                    "to_dict": result.encode(),
                    "not_temporal": forward.Forward.check(
                        held, {"f": 0.5}, encode, temporal=False, seed=0
                    ),
                    "no_source": forward.Forward.check(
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
        found = qualify.Stage(
            features=frame,
            codes=codes,
            survivors=["a", "b"],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            candidates=["a", "b", "g"],
            reference=reference,
            sensitive=["g"],
            directory=tmp_path,
        ).run()
        bare = qualify.Stage(
            features=frame,
            codes=codes,
            survivors=[],
            multiclass=False,
            choices=RICH[:1],
            seed=1,
            permutations=20,
            directory=tmp_path,
        ).run()
        stability = report.Stability(found=found, note="note").encode()
        drift = report.Shift(found=found).encode()
        grid = multiverse.Grid.universe(RICH, 1)
        golden.check(
            "robustness_qualify",
            {
                "run": found,
                "fragile": found.fragile,
                "bare": bare,
                "stability_report": stability,
                "report": drift,
                "validate": [
                    golden.outcome(report.Shift.check, stability),
                    golden.outcome(report.Shift.check, drift),
                    golden.outcome(report.Shift.check, {"x": 1}),
                ],
                "conform": [
                    golden.outcome(report.Stability.check, stability),
                    golden.outcome(report.Stability.check, {}),
                ],
                "require": golden.outcome(
                    report.Document.require, {"a": 1}, ("a", "b"), "doc"
                ),
                "periodic": golden.outcome(
                    report.Shift.periodic, {"status": "pass"}
                ),
                "authorize": [
                    qualify.Stage(
                        features=pandas.DataFrame(),
                        codes=pandas.Series(dtype=float),
                        survivors=(),
                        multiclass=False,
                        choices=(),
                        seed=0,
                        permutations=0,
                        rule=estimation.Thresholds(),
                    ).authorize(None),
                    qualify.Stage(
                        features=pandas.DataFrame(),
                        codes=pandas.Series(dtype=float),
                        survivors=(),
                        multiclass=False,
                        choices=(),
                        seed=0,
                        permutations=0,
                        rule=estimation.Thresholds(agreement=0.9),
                    ).authorize(certificates.Store()),
                ],
                "triage": [
                    qualify.Stage(
                        features=pandas.DataFrame(),
                        codes=pandas.Series(dtype=float),
                        survivors=["a"],
                        multiclass=False,
                        choices=(),
                        seed=0,
                        permutations=0,
                    ).triage(grid, ()),
                    qualify.Stage(
                        features=pandas.DataFrame(),
                        codes=pandas.Series(dtype=float),
                        survivors=["a"],
                        multiclass=True,
                        choices=(),
                        seed=0,
                        permutations=0,
                    ).triage(grid, ("n",)),
                    qualify.Stage(
                        features=pandas.DataFrame(),
                        codes=pandas.Series(dtype=float),
                        survivors=[],
                        multiclass=False,
                        choices=(),
                        seed=0,
                        permutations=0,
                    ).triage(grid, ()),
                ],
                "compare": qualify.Stage(
                    features=frame,
                    codes=pandas.Series(dtype=float),
                    survivors=(),
                    multiclass=False,
                    choices=(),
                    seed=1,
                    permutations=20,
                    reference=reference,
                    candidates=["a", "b", "g"],
                ).compare(certificates.Store()),
                "represent": qualify.Stage(
                    features=frame,
                    codes=pandas.Series(dtype=float),
                    survivors=(),
                    multiclass=False,
                    choices=(),
                    seed=0,
                    permutations=0,
                    reference=reference,
                    sensitive=["g"],
                ).represent(),
                "shifts": prefilter.Prefilter(
                    compute=None, requested=False, rows=len(frame), seed=1
                ).shifts(found.shift),
                "gather": prefilter.Prefilter(
                    compute=None, requested=False, rows=len(frame), seed=1
                ).gather(found),
            },
            masked=WALL,
        )

    def test_render(self, golden, tmp_path):
        frame, codes = World.frame()
        found = qualify.Stage(
            features=frame,
            codes=codes,
            survivors=["a"],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            candidates=["a", "b"],
            reference=World.reference(),
            directory=tmp_path,
        ).run()
        stability = report.Stability(found=found).encode()
        drift = report.Shift(found=found).encode()
        page = html_report.Page(stability=stability, shift=drift).render()
        specs = (
            stability["findings"][0]["specs"] if stability["findings"] else []
        )
        golden.check(
            "robustness_html",
            {
                "esc": html_report.Page.esc("<a & 'b'>"),
                "curve": html_report.Page.curve(specs),
                "section": html_report.Page(
                    stability=stability, shift={}
                ).section(),
                "depict": html_report.Page(stability={}, shift=drift).depict(),
                "render": page,
            },
            masked=WALL,
        )


class TestPrefilter:
    def test_withdraw(self, golden, tmp_path):
        frame, codes = World.frame()

        def compute(columns):
            return qualify.Stage(
                features=frame,
                codes=codes,
                survivors=list(columns),
                multiclass=False,
                choices=RICH,
                seed=1,
                permutations=20,
                directory=tmp_path,
            ).run()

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
