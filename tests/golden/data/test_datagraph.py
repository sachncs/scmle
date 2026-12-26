"""Golden tests of the graph modality."""

import datetime

from scmle.data.modalities.graph import dataset
from scmle.data.modalities.graph import elements
from scmle.data.modalities.graph import files
from scmle.data.modalities.graph import identity
from scmle.data.modalities.graph import preparation
from scmle.data.modalities.graph import survey


class Graphs:
    """Small deterministic graphs."""

    @staticmethod
    def at(day):
        """A UTC day of January 2020."""
        return datetime.datetime(2020, 1, day, tzinfo=datetime.UTC)

    @staticmethod
    def timed():
        """A directed, timed, labelled graph with node features."""
        nodes = [elements.Node(name, (float(index), float(index % 3)), label="ab"[index % 2]) for index, name in enumerate("abcdefghij")]
        pairs = [("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "a", 4), ("e", "f", 5), ("f", "g", 6),
                 ("g", "h", 7), ("h", "e", 8), ("a", "e", 9), ("i", "j", 10), ("a", "b", 11)]
        edges = [elements.Edge(s, t, weight=float(day) / 2, relation="r" if day % 2 else "q", time=Graphs.at(day)) for s, t, day in pairs]
        return dataset.Dataset.connect(edges, nodes=nodes, feature_names=("f1", "f2"))

    @staticmethod
    def plain():
        """An undirected graph with an isolated node."""
        edges = [elements.Edge("a", "b"), elements.Edge("b", "c"), elements.Edge("d", "e")]
        return dataset.Dataset.connect(edges, nodes=["a", "b", "c", "d", "e", "z"], directed=False)


class TestElements:
    """`elements`, `files` and `identity`."""

    def testelements(self, golden, tmp_path):
        shifted = datetime.datetime(2020, 1, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=1)))
        (tmp_path / "edges.jsonl").write_text(
            '{"source": "a", "target": "b", "weight": 2, "when": "2020-01-01T00:00:00Z"}\n\n'
            '{"source": "b", "target": "c", "relation": "x", "when": "2020-01-02T00:00:00Z"}\n'
        )
        (tmp_path / "edges.csv").write_text("source,target,weight\na,b,1.5\nb,c,2\n")
        (tmp_path / "bad.jsonl").write_text("{\n")
        records = [{"source": "a", "target": "b"}, {"source": "b", "target": "a", "weight": 3, "relation": "back"}]
        observed = {
            "node": [elements.Node("a", (1, 2.5), label="x")] + [golden.capture(elements.Node, *args) for args in
                     ((" ",), (1,), ("a", ("1",)), ("a", (float("nan"),)))],
            "edge": [elements.Edge("a", "b", weight=2, time=shifted)] + [golden.capture(lambda k: elements.Edge(**{"source": "a", "target": "b", **k}), keywords)
                     for keywords in ({"source": ""}, {"weight": -1}, {"weight": float("inf")}, {"relation": " "}, {"time": "2020-01-01"})],
            "normalize": [golden.capture(elements.normalize, value) for value in ("2020-01-01T05:00:00+05:00", shifted, "2020-01-01", "bad", 5)],
            "issue": elements.Issue("code", "message", ("a",)).to_dict() if hasattr(elements, "Issue") else None,
            "lines": golden.capture(files.lines, tmp_path / "edges.jsonl"),
            "linesbad": golden.capture(files.lines, tmp_path / "bad.jsonl"),
            "edgelist": [golden.capture(files.edgelist, tmp_path / "edges.jsonl", time_column="when"),
                         golden.capture(files.edgelist, tmp_path / "edges.csv"),
                         golden.capture(files.edgelist, tmp_path / "missing.csv")],
            "link": [golden.capture(files.link, records), golden.capture(files.link, [{"source": "a"}]),
                     golden.capture(files.link, [{"src": "a", "dst": "b", "w": 2}], source_column="src", target_column="dst", weight_column="w")],
            "identify": [identity.identify(Graphs.plain().nodes, Graphs.plain().edges, False),
                         identity.identify(Graphs.timed().nodes, Graphs.timed().edges, True, ("f1", "f2"))],
            "load": golden.capture(lambda: (lambda g: [g.nodes, g.edges, g.directed])(dataset.Dataset.load(tmp_path / "edges.jsonl", time_column="when"))),
        }
        golden.check("elements", observed)


class TestGraph:
    """`dataset`, `structure`, `survey` and `preparation`."""

    def testsurvey(self, golden):
        timed, plain = Graphs.timed(), Graphs.plain()
        observed = {}
        loop = dataset.Dataset.connect([elements.Edge("a", "b"), elements.Edge("c", "c")], directed=False)
        for name, graph in (("timed", timed), ("plain", plain), ("loop", loop)):
            observed[name] = {
                "dataset": graph,
                "identifiers": graph.identifiers,
                "identity": graph.identity,
                "validate": graph.validate().to_dict(),
                "valid": [graph.validate().valid, graph.validate().codes],
                "ensure": golden.capture(graph.ensure),
                "prepare": golden.capture(preparation.prepare, graph),
                "canonicalize": [graph.canonicalize(edge) for edge in graph.edges[:3]],
                "components": graph.components(),
                "census": graph.census().to_dict(),
                "inspect": graph.inspect().to_dict(),
                "tally": graph.tally(),
                "profile": graph.profile().to_dict(),
                "curate": graph.curate().to_dict(),
                "timeline": survey.timeline(graph.edges),
                "findings": golden.capture(survey.findings, graph, graph.profile(), survey.timeline(graph.edges), {"str:a": 2, "unlabeled": 1}),
            }
        observed["badgraph"] = [golden.capture(dataset.Dataset.connect, [elements.Edge("a", "b")], nodes=["a"]),
                                golden.capture(dataset.Dataset.connect, [], nodes=[])]
        golden.check("survey", observed)

    def testpreparation(self, golden):
        timed, plain = Graphs.timed(), Graphs.plain()
        observed = {
            "apportion": [preparation.apportion((0.8, 0.1, 0.1), count) for count in (1, 3, 10, 17)],
            "debut": preparation.debut(timed),
            "chronicle": preparation.chronicle(timed),
            "arrange": [preparation.arrange(timed, 0), golden.capture(preparation.arrange, plain, 1)],
            "induct": [preparation.induct(timed, seed=1), golden.capture(preparation.induct, plain, 0.6, 0.2, 0.2, seed=2)],
            "divisions": preparation.induct(timed, seed=1).divisions,
            "badinduct": golden.capture(preparation.induct, timed, 0.5, 0.5, 0.5),
            "valence": preparation.valence(timed),
            "valenceplain": golden.capture(preparation.valence, plain),
            "featurize": [preparation.featurize([[1.0, 2.0], [3.0, 6.0]], 2, standardize=False),
                          preparation.featurize([[1.0, 2.0], [3.0, 6.0]], 2, standardize=True)],
            "prepare": [preparation.prepare(timed), golden.capture(preparation.prepare, plain, standardize=True),
                        preparation.prepare(timed, include_structural=False)],
            "shape": preparation.prepare(timed).shape,
            "materialize": preparation.prepare(timed).materialize(),
            "limits": [golden.capture(preparation.prepare, timed, max_nodes=2), golden.capture(preparation.prepare, timed, max_features=1)],
        }
        golden.check("preparation", observed)
