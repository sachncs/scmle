"""Golden tests of `scmle.data.profiling` and `scmle.data.validation`."""

import numpy
import pandas

from scmle.contracts import tasks
from scmle.contracts.data import profiles
from scmle.data.profiling import label_noise
from scmle.data.profiling import missingness
from scmle.data.profiling import purity
from scmle.data.profiling import representativeness
from scmle.data.validation import columns
from scmle.data.validation import dates
from scmle.data.validation import target


class Frames:
    """Seeded frames for the quality checks."""

    @staticmethod
    def labelled(rows=120, seed=0):
        """Two informative features, one noise feature and a binary label."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.normal(size=rows),
            }
        )
        labels = pandas.Series(((frame.a + frame.b) > 0).astype(int), name="y")
        labels.iloc[:6] = 1 - labels.iloc[:6]
        return frame, labels

    @staticmethod
    def mixed(rows=60, seed=1):
        """Numeric, categorical, text, date and boolean columns."""
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "number": rng.normal(size=rows),
                "count": rng.integers(0, 5, size=rows),
                "level": rng.choice(["red", "green", "blue"], size=rows),
                "words": [
                    f"word{i % 7} text number {i} with several tokens here"
                    for i in range(rows)
                ],
                "when": [f"2026-01-{1 + i % 28:02d}" for i in range(rows)],
                "flag": rng.choice([True, False], size=rows),
                "ident": [f"id{i}" for i in range(rows)],
                "constant": ["same"] * rows,
            }
        )


class TestProfiling:
    """`profiling`: label noise, missingness, purity, representativeness."""

    def testnoise(self, golden):
        features, labels = Frames.labelled()
        noise = label_noise.Noise.contradict(features, labels, seed=0)
        observed = {
            "ways": [
                label_noise.Budget(columns=0, classes=k).ways
                for k in (2, 3, 10)
            ],
            "cost": [
                label_noise.Budget(columns=10, classes=2).cost(1000),
                label_noise.Budget(columns=200, classes=5).cost(50000),
            ],
            "affordable": [
                label_noise.Budget(columns=10, classes=2).affordable(1.0),
                label_noise.Budget(columns=500, classes=20).affordable(0.01),
            ],
            "plan": [
                label_noise.Budget(columns=10, classes=2).plan(1.0),
                label_noise.Budget(columns=500, classes=20).plan(0.01),
                label_noise.Budget(columns=5, classes=2).plan(1e-9),
            ],
            "contradict": noise.encode(),
            "attest": noise.attest(120, 120, 0, 5000, (3, 3)),
            "inspect": label_noise.Check(features, labels, seed=0).inspect(
                threads=1
            ),
            "inspectsmall": label_noise.Check(
                features.head(8), labels.head(8), seed=0
            ).inspect(threads=1),
            "inspectone": label_noise.Check(
                features, pandas.Series([1] * 120, name="y"), seed=0
            ).inspect(threads=1),
            "inspecttight": label_noise.Check(features, labels, seed=0).inspect(
                allowance=1e-9, threads=1
            ),
            "unevaluated": label_noise.Check(
                features, labels, seed=0
            ).unevaluated(
                "note", "skipped", "reason", "why", (1, 2, 3), (4, 5)
            ),
            "skip": label_noise.Check(
                features.head(10), labels.head(10), seed=0
            ).skip(2, 0.5),
        }
        golden.check("noise", observed)

    def testmissingness(self, golden):
        rng = numpy.random.default_rng(3)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=200),
                "b": rng.normal(size=200),
                "c": rng.normal(size=200),
            }
        )
        labels = pandas.Series(rng.integers(0, 2, size=200), name="y")
        frame.loc[labels == 1, "a"] = numpy.nan
        frame.loc[::5, "b"] = numpy.nan
        values = pandas.Series(rng.normal(size=200), name="v")
        observed = {
            "chisquare": missingness.Missingness(frame, labels, True).chisquare(
                frame["a"].isna()
            ),
            "mannwhitney": missingness.Missingness(
                frame, values, False
            ).mannwhitney(frame["b"].isna()),
            "classification": [
                item.encode()
                for item in missingness.Missingness(frame, labels, True).assess(
                    ["a", "b", "c"]
                )
            ],
            "regression": [
                item.encode()
                for item in missingness.Missingness(
                    frame, values, False
                ).assess(["a", "b", "c"])
            ],
        }
        golden.check("missingness", observed)

    def testpurity(self, golden):
        rng = numpy.random.default_rng(4)
        keys = pandas.Series(rng.integers(0, 10, size=100))
        labels = pandas.Series((keys % 2).astype(int))
        noise = pandas.Series(rng.integers(0, 2, size=100))
        values = pandas.Series(rng.normal(size=100))
        observed = {
            "determinacy": [
                purity.Purity(labels).determinacy(keys),
                purity.Purity(noise).determinacy(keys),
                purity.Purity(noise).determinacy(pandas.Series(range(100))),
            ],
            "stump": [
                purity.Purity(labels).stump(keys.astype(float)),
                purity.Purity(noise).stump(values),
                purity.Purity(noise).stump(pandas.Series([1.0] * 100)),
            ],
        }
        golden.check("purity", observed)

    def testrepresentativeness(self, golden):
        rng = numpy.random.default_rng(5)
        sample = pandas.DataFrame(
            {"a": rng.normal(size=150), "k": rng.choice(["x", "y"], size=150)}
        )
        same = pandas.DataFrame(
            {"a": rng.normal(size=150), "k": rng.choice(["x", "y"], size=150)}
        )
        shifted = pandas.DataFrame(
            {
                "a": rng.normal(loc=1.0, size=150),
                "k": rng.choice(["x", "y", "z"], size=150),
            }
        )
        found = representativeness.Representativeness.distinguish(
            sample, shifted, seed=0
        )
        observed = {
            "contrast": [
                representativeness.Gap.contrast(sample["a"], shifted["a"]),
                representativeness.Gap.contrast(sample["k"], shifted["k"]),
            ],
            "distinguish": found.encode(),
            "attest": found.attest(150, 150, 150, 150, 0, ("a", "k")),
            "same": representativeness.Comparison(
                sample, same, seed=0
            ).assess(),
            "shifted": representativeness.Comparison(
                sample, shifted, seed=0
            ).assess(),
            "disjoint": representativeness.Comparison(
                sample, pandas.DataFrame({"q": [1, 2, 3]}), seed=0
            ).assess(),
            "tiny": representativeness.Comparison(
                sample.head(3), same.head(3), seed=0
            ).assess(),
            "withhold": representativeness.Comparison(
                pandas.DataFrame({"a": [0.0]}),
                pandas.DataFrame({"a": [0.0, 1.0]}),
                seed=0,
            ).withhold("note", (1, 2), None, "limited"),
        }
        golden.check("representativeness", observed)


class TestValidation:
    """`validation`: column families, dates and target checks."""

    def testcolumns(self, golden):
        frame = Frames.mixed()
        labels = pandas.Series(numpy.arange(60) % 2, name="y")
        frame.loc[::4, "number"] = numpy.nan
        observed = {
            "entropy": {
                name: columns.Categorical.entropy(frame[name])
                for name in ("level", "constant", "count")
            },
            "rate": columns.Quantitative.rate(
                pandas.Series([1.0, 2.0, 3.0, 4.0, 100.0, -50.0])
            ),
            "scrub": columns.Quantitative.scrub(
                pandas.Series(["1", "x", "inf", None, 2.5])
            ),
            "floating": columns.Quantitative.floating(
                numpy.array([["1", "x"], ["inf", "2"]], dtype=object)
            ),
            "stringify": columns.Text.stringify(
                numpy.array([["a"], [None], [1]], dtype=object)
            ),
            "objectify": columns.Categorical.objectify(
                numpy.array([[1, None], ["x", 2.0]], dtype=object)
            ),
            "temporal": columns.Datetime.temporal(
                frame[["when", "level"]].head(3)
            ),
            "families": {},
        }
        options = profiles.Preprocessing()
        for name in frame.columns:
            family = columns.Family.categorize(frame[name])
            observed["families"][name] = {
                "family": type(family).__name__,
                "statistics": golden.capture(family.statistics, frame[name]),
                "rationale": golden.capture(family.rationale, frame[name]),
                "transformer": golden.capture(
                    lambda f: repr(f.transformer(options)), family
                ),
                "association": golden.capture(
                    family.association, frame[name], labels, tasks.Task.BINARY
                ),
                "regression": golden.capture(
                    family.association,
                    frame[name],
                    labels.astype(float),
                    tasks.Task.REGRESSION,
                ),
                "discriminate": golden.capture(
                    family.discriminate, frame[name], labels, tasks.Task.BINARY
                ),
                "align": golden.capture(family.align, frame[name], labels),
                "matches": {
                    kind.__name__: kind().matches(frame[name])
                    for kind in (
                        columns.Quantitative,
                        columns.Datetime,
                        columns.Text,
                        columns.Categorical,
                    )
                },
            }
        golden.check("columns", observed)

    def testdates(self, golden):
        cases = {
            "iso": pandas.Series(["2026-01-01", "2026-02-03", None]),
            "isotime": pandas.Series(
                ["2026-01-01T10:00:00", "2026-02-03T11:30:00"]
            ),
            "mixed": pandas.Series(["2026-01-01", "2026-01-01T10:00:00"]),
            "slashes": pandas.Series(["01/02/2026", "03/04/2026"]),
            "numbers": pandas.Series([1, 2, 3]),
            "words": pandas.Series(["a", "b"]),
            "empty": pandas.Series([None, None], dtype=object),
        }
        observed = {
            name: {
                "iso": dates.Column(series).iso(),
                "texts": dates.Column(series).texts(),
            }
            for name, series in cases.items()
        }
        golden.check("dates", observed)

    def testtarget(self, golden):
        frame = pandas.DataFrame(
            {
                "event": [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
                "partial": [1, 0, None, 1, 0, 1, 1, 1, 0, 1, 1, 1],
                "arm": [0, 1] * 6,
                "onearm": [1] * 12,
                "value": numpy.linspace(0, 1, 12),
                "label": ["a", "b", "c"] * 4,
            }
        )
        observed = {
            "quantitative": [
                target.Resolver.quantitative(frame[name])
                for name in ("event", "value", "label")
            ]
            + [target.Resolver.quantitative(pandas.Series([True, False]))],
            "check": {
                name: golden.capture(target.Labels(frame).events, name)
                for name in ("event", "partial", "value", "missing", None)
            },
            "treatment": {
                name: golden.capture(target.Labels(frame).treatment, name)
                for name in ("arm", "onearm", "partial", "missing", None)
            },
            "targets": [
                golden.capture(
                    target.Labels(frame).targets,
                    ["event", "arm"],
                    tasks.Task.MULTILABEL,
                ),
                golden.capture(
                    target.Labels(frame).targets,
                    ["value", "event"],
                    tasks.Task.MULTIOUTPUT,
                ),
                golden.capture(
                    target.Labels(frame).targets,
                    ["partial"],
                    tasks.Task.MULTILABEL,
                ),
                golden.capture(
                    target.Labels(frame).targets,
                    ["label", "value"],
                    tasks.Task.MULTILABEL,
                ),
                golden.capture(
                    target.Labels(frame).targets,
                    ["ghost"],
                    tasks.Task.MULTIOUTPUT,
                ),
            ],
        }
        series = {
            "binary": pandas.Series([0, 1] * 20),
            "multiclass": pandas.Series(["a", "b", "c"] * 15),
            "regression": pandas.Series(numpy.linspace(0, 10, 40)),
            "integers": pandas.Series(numpy.arange(40) % 25),
            "ordinal": pandas.Series(["low", "mid", "high"] * 10),
            "single": pandas.Series([1] * 10),
        }
        resolved = {}
        for task in (
            "auto",
            "binary_classification",
            "regression",
            "ordinal",
            "survival",
            "uplift",
            "ranking",
        ):
            order = ["low", "mid", "high"] if task == "ordinal" else []
            extra = (
                {"event": "e"}
                if task == "survival"
                else {"treatment": "t"}
                if task == "uplift"
                else {}
            )
            extra = {"query": "q"} if task == "ranking" else extra
            spec = golden.capture(
                tasks.Config,
                data=tasks.Dataset(uri="m", target="y", order=order, **extra),
                task=task,
            )
            if isinstance(spec, dict):
                resolved[task] = spec
                continue
            resolver = target.Resolver.choose(spec)
            resolved[task] = {
                name: golden.capture(resolver.resolve, values)
                for name, values in series.items()
            }
        auto = target.Resolver.choose(
            tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        )
        observed["resolve"] = resolved
        observed["infer"] = {
            name: golden.capture(auto.decide, values)
            for name, values in series.items()
        }
        golden.check("target", observed)
