"""Golden tests of `feature_graph`, `transformers`, `embedding` and `reference`."""

import numpy
import pandas

from scmle.contracts import tasks
from scmle.contracts.data import profiles
from scmle.data import embedding
from scmle.data import feature_graph
from scmle.data import reference
from scmle.data import transformers
from scmle.data.feature_graph import registry


class Graph:
    """Graph nodes and frames shared by the feature graph tests."""

    @staticmethod
    def node(name, op, inputs, **params):
        """One graph node."""
        return tasks.Node(name=name, op=op, inputs=list(inputs), params=params)

    @staticmethod
    def rowwise():
        """Every row-wise operation once."""
        node = Graph.node
        return [
            node("sq", "sqrt", ["a"]),
            node("total", "sum", ["a", "b"]),
            node("gap", "difference", ["a", "b"]),
            node("prod", "product", ["a", "b"]),
            node("ratio", "ratio", ["a", "b"]),
            node("l1p", "log1p", ["a"]),
            node("absolute", "abs", ["b"]),
            node("sqr", "square", ["b"]),
            node("miss", "is_missing", ["c"]),
            node("clipped", "clip", ["a"], lower=0.1, upper=0.9),
            node("z", "standardize", ["a"]),
            node("bucket", "bin", ["a"], bins=3),
            node("month", "datepart", ["when"], part="month"),
            node("hour", "datepart", ["when"], part="hour"),
            node("dow", "datepart", ["when"], part="dayofweek"),
        ]

    @staticmethod
    def frame():
        """A small numeric and dated frame."""
        return pandas.DataFrame(
            {
                "a": [1.0, 4.0, 9.0, 16.0, 25.0, 0.5],
                "b": [2.0, 0.0, 3.0, -1.0, 5.0, 2.0],
                "c": [1.0, None, 3.0, None, 5.0, 6.0],
                "when": pandas.to_datetime(
                    [
                        "2026-01-01 03:00",
                        "2026-02-14 12:00",
                        "2026-03-01 00:00",
                        "2026-04-30 23:00",
                        "2026-05-05 00:00",
                        "2026-06-06 06:00",
                    ]
                ),
            }
        )

    @staticmethod
    def series():
        """A grouped, timed frame."""
        return pandas.DataFrame(
            {
                "grp": ["x", "x", "x", "y", "y", "x"],
                "t": [1, 2, 3, 1, 2, 4],
                "v": [1.0, 3.0, 6.0, 10.0, 20.0, 10.0],
                "y": [0, 1, 0, 1, 0, 1],
            }
        )

    @staticmethod
    def ordered():
        """Every ordered operation once."""
        node = Graph.node
        return [
            node("prev", "lag", ["v"], k=1),
            node("change", "diff", ["v"], k=1),
            node("avg2", "rolling_mean", ["v"], window=2),
            node("run", "expanding_mean", ["v"]),
            node("vol", "rolling_std", ["v"], window=3),
        ]


class TestDerivation:
    """`feature_graph`: registry, transformer and temporal builder."""

    def testregistry(self, golden):
        node = Graph.node
        available = {"a", "b", "t", "y"}
        cases = {
            "ok": ([node("s", "sum", ["a", "b"])], {}),
            "unknown": ([node("s", "frobnicate", ["a"])], {}),
            "arity": ([node("s", "ratio", ["a"])], {}),
            "params": ([node("s", "clip", ["a"], bogus=1)], {}),
            "columns": ([node("s", "log1p", ["ghost"])], {}),
            "clash": ([node("a", "log1p", ["b"])], {}),
            "target": ([node("leak", "lag", ["y"])], {"time": "t"}),
            "notime": ([node("p", "lag", ["a"])], {}),
            "series": (
                [node("p", "lag", ["a"]), node("q", "sum", ["p", "b"])],
                {"time": "t"},
            ),
        }
        observed = {}
        for name, (nodes, extra) in cases.items():
            spec = golden.capture(tasks.Dataset, uri="m", target="y", **extra)
            if isinstance(spec, dict):
                observed[name] = spec
                continue
            observed[name] = golden.capture(
                registry.Graph(
                    nodes=tuple(tasks.Derivation(nodes=nodes).nodes)
                ).validate,
                available,
                spec,
            )
        derivation = tasks.Derivation(nodes=Graph.rowwise() + Graph.ordered())
        ordered, rowwise = registry.Graph(
            nodes=tuple(derivation.nodes)
        ).segregate()
        observed["segregate"] = [
            [item.name for item in ordered],
            [item.name for item in rowwise],
        ]
        observed["roots"] = registry.Graph(nodes=tuple(Graph.rowwise())).roots(
            {"sq"}
        )
        observed["lookup"] = {
            name: golden.capture(
                lambda n: type(feature_graph.Operation.lookup(n)).__name__, name
            )
            for name in (
                "sqrt",
                "sum",
                "lag",
                "rolling_mean",
                "datepart",
                "bin",
                "nope",
            )
        }
        golden.check("registry", observed)

    def testtransformer(self, golden):
        frame = Graph.frame()
        transformer = feature_graph.Transformer(tuple(Graph.rowwise())).fit(
            frame
        )
        later = frame.assign(a=[100.0, -5.0, 2.0, 3.0, 4.0, 5.0])
        observed = {
            "transform": transformer.transform(frame),
            "later": transformer.transform(later),
            "states": transformer.states_,
            "chained": feature_graph.Transformer(
                (
                    Graph.node("s", "sum", ["a", "b"]),
                    Graph.node("big", "square", ["s"]),
                )
            )
            .fit(frame)
            .transform(frame),
            "empty": feature_graph.Transformer().fit(frame).transform(frame),
            "missing": golden.capture(
                transformer.transform, frame.drop(columns="a")
            ),
        }
        golden.check("transformer", observed)

    def testtemporal(self, golden):
        frame = Graph.series()
        builder = feature_graph.Temporal(Graph.ordered(), "grp", "t")
        history = builder.retain(frame)
        later = pandas.DataFrame(
            {"grp": ["x", "y"], "t": [5, 3], "v": [11.0, 21.0], "y": [0, 0]}
        )
        observed = {
            "historical": builder.historical,
            "depth": builder.depth,
            "identify": builder.identify(frame),
            "apply": builder.apply(frame),
            "compute": builder.compute(frame),
            "retain": history,
            "backfill": feature_graph.Temporal(
                Graph.ordered(), "grp", "t", history
            ).backfill(later),
            "applyhistory": feature_graph.Temporal(
                Graph.ordered(), "grp", "t", history
            ).apply(later),
            "single": feature_graph.Temporal(
                [Graph.node("prev", "lag", ["v"])], None, "t"
            ).apply(frame),
            "notime": golden.capture(
                feature_graph.Temporal(
                    [Graph.node("prev", "lag", ["v"])], "grp", "t"
                ).apply,
                frame.drop(columns="t"),
            ),
        }
        golden.check("temporal", observed)


class TestTransformers:
    """`transformers`: logarithm, vectorizer and asinh."""

    def testtransformers(self, golden):
        numbers = numpy.array([[0.0, 1.0], [9.0, -2.0], [99.0, 3.0]])
        texts = pandas.Series(
            ["the cat sat", "the dog ran", "a cat and a dog", ""]
        )
        logarithm = transformers.Logarithm().fit(numbers)
        vectorizer = transformers.Vectorizer(max_terms=5).fit(texts)
        asinh = transformers.Asinh().fit(numpy.array([1.0, 10.0, 100.0]))
        forward = asinh.transform(numpy.array([1.0, -10.0, 1000.0]))
        observed = {
            "logarithm": logarithm.transform(numbers),
            "lognames": logarithm.get_feature_names_out(["x", "y"]),
            "vectorizer": vectorizer.transform(texts).toarray(),
            "vectornames": vectorizer.get_feature_names_out(),
            "asinh": forward,
            "inverse": asinh.inverse_transform(forward),
            "params": [
                logarithm.get_params(),
                vectorizer.get_params(),
                asinh.get_params(),
            ],
        }
        golden.check("transformers", observed)


class TestEmbedding:
    """`embedding`: the embedder with its worker replaced."""

    def testembedding(self, golden, monkeypatch):
        texts = pandas.Series(
            ["alpha beta", "beta gamma", "alpha beta", "delta"]
        )

        class Down:
            def request(self, *arguments):
                raise RuntimeError("worker unavailable")

        class Fixed:
            def request(self, name, arguments):
                model, unique = arguments
                return [
                    [float(len(text)), float(index)]
                    for index, text in enumerate(unique)
                ], len(unique)

        monkeypatch.setattr(embedding.worker.Client, "shared", Down)
        fallback = embedding.Embedder(fallback_terms=4).fit(texts)
        values = fallback.transform(texts).toarray()
        names = golden.capture(fallback.get_feature_names_out)
        monkeypatch.setattr(embedding.worker.Client, "shared", Fixed)
        embedder = embedding.Embedder("fixed/model").fit(texts)
        observed = {
            "flatten": embedding.Embedder.flatten(
                pandas.DataFrame({"a": ["x", "y"], "b": [1, 2]})
            ),
            "fallbackmode": fallback.mode_,
            "fallback": values,
            "fallbacknames": names,
            "mode": [embedder.mode_, embedder.width_],
            "transform": embedder.transform(texts),
            "encoded": embedder.encoded_,
            "names": golden.capture(embedder.get_feature_names_out),
        }
        golden.check("embedding", observed)


class TestReference:
    """`reference`: drift references and the baseline profile."""

    def testreference(self, golden):
        rng = numpy.random.default_rng(0)
        numbers = pandas.Series(rng.normal(size=200))
        shifted = pandas.Series(rng.normal(loc=0.5, size=150))
        levels = pandas.Series(
            rng.choice(["a", "b", "c"], size=200, p=[0.6, 0.3, 0.1])
        )
        drifted = pandas.Series(rng.choice(["a", "b", "d"], size=100))
        deciles = reference.Deciles.fit(numbers)
        frequencies = reference.Frequencies.fit(levels)
        observed = {}
        for name, ref, same, other in (
            ("deciles", deciles, numbers, shifted),
            ("frequencies", frequencies, levels, drifted),
        ):
            observed[name] = {
                "dict": ref.encode(),
                "expected": ref.expected(),
                "proportions": ref.proportions(other),
                "psisame": ref.psi(same),
                "psi": ref.psi(other),
                "estimate": ref.estimate(100),
                "adjust": ref.adjust(other),
                "rate": ref.rate(other.where(other.index % 7 != 0)),
                "rebuild": reference.Reference.decode(ref.encode()).encode(),
            }
        observed["levels"] = frequencies.levels()
        observed["store"] = [frequencies.store(value) for value in ("a", "zzz")]
        observed["divergence"] = [
            reference.Reference.divergence(
                numpy.array([0.5, 0.5]), numpy.array([0.4, 0.6])
            ),
            reference.Reference.divergence(
                numpy.array([1.0, 0.0]), numpy.array([0.0, 1.0])
            ),
        ]
        observed["rebuildbad"] = golden.capture(
            reference.Reference.decode, {"kind": "nope"}
        )
        features = pandas.DataFrame({"n": numbers, "k": levels})
        plan = profiles.Blueprint(numeric=("n",), categorical=("k",))
        baseline = reference.Baseline.build(
            features, plan, numbers.rename("score"), "score", {"auc": 0.75}
        )
        observed["baseline"] = baseline.encode()
        observed["baselineroundtrip"] = (
            reference.Baseline.decode(baseline.encode()).encode()
            == baseline.encode()
        )
        golden.check("reference", observed)
