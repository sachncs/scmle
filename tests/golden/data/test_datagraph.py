"""Golden tests of the graph modality."""

import datetime

from scmle.data.modalities.graph import dataset
from scmle.data.modalities.graph import elements
from scmle.data.modalities.graph import files


class Graphs:
    """Small deterministic graphs."""

    @staticmethod
    def at(day):
        """A UTC day of January 2020."""
        return datetime.datetime(2020, 1, day, tzinfo=datetime.UTC)

    @staticmethod
    def timed():
        """A directed, timed, labelled graph with node features."""
        nodes = [
            elements.Node(
                identifier=name,
                features=(float(index), float(index % 3)),
                label="ab"[index % 2],
            )
            for index, name in enumerate("abcdefghij")
        ]
        pairs = [
            ("a", "b", 1),
            ("b", "c", 2),
            ("c", "d", 3),
            ("d", "a", 4),
            ("e", "f", 5),
            ("f", "g", 6),
            ("g", "h", 7),
            ("h", "e", 8),
            ("a", "e", 9),
            ("i", "j", 10),
            ("a", "b", 11),
        ]
        edges = [
            elements.Edge(
                source=s,
                target=t,
                weight=float(day) / 2,
                relation="r" if day % 2 else "q",
                time=Graphs.at(day),
            )
            for s, t, day in pairs
        ]
        return dataset.Dataset.connect(
            edges, nodes=nodes, feature_names=("f1", "f2")
        )

    @staticmethod
    def plain():
        """An undirected graph with an isolated node."""
        edges = [
            elements.Edge(source="a", target="b"),
            elements.Edge(source="b", target="c"),
            elements.Edge(source="d", target="e"),
        ]
        return dataset.Dataset.connect(
            edges, nodes=["a", "b", "c", "d", "e", "z"], directed=False
        )


class TestElements:
    """`elements`, `files` and `identity`."""

    def testelements(self, golden, tmp_path):
        shifted = datetime.datetime(
            2020, 1, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=1))
        )
        (tmp_path / "edges.jsonl").write_text(
            '{"source": "a", "target": "b", "weight": 2, "when": "2020-01-01T00:00:00Z"}\n\n'
            '{"source": "b", "target": "c", "relation": "x", "when": "2020-01-02T00:00:00Z"}\n'
        )
        (tmp_path / "edges.csv").write_text(
            "source,target,weight\na,b,1.5\nb,c,2\n"
        )
        (tmp_path / "bad.jsonl").write_text("{\n")
        records = [
            {"source": "a", "target": "b"},
            {"source": "b", "target": "a", "weight": 3, "relation": "back"},
        ]
        observed = {
            "node": [
                elements.Node(identifier="a", features=(1, 2.5), label="x")
            ]
            + [
                golden.capture(
                    elements.Node,
                    **dict(zip(("identifier", "features"), args, strict=False)),
                )
                for args in (
                    (" ",),
                    (1,),
                    ("a", ("1",)),
                    ("a", (float("nan"),)),
                )
            ],
            "edge": [
                elements.Edge(source="a", target="b", weight=2, time=shifted)
            ]
            + [
                golden.capture(
                    lambda k: elements.Edge(
                        **{"source": "a", "target": "b", **k}
                    ),
                    keywords,
                )
                for keywords in (
                    {"source": ""},
                    {"weight": -1},
                    {"weight": float("inf")},
                    {"relation": " "},
                    {"time": "2020-01-01"},
                )
            ],
            "normalize": [
                golden.capture(elements.Edge.normalize, value)
                for value in (
                    "2020-01-01T05:00:00+05:00",
                    shifted,
                    "2020-01-01",
                    "bad",
                    5,
                )
            ],
            "issue": elements.Issue(
                code="code", message="message", affected=("a",)
            ).encode()
            if hasattr(elements, "Issue")
            else None,
            "lines": golden.capture(
                files.Edgelist.lines, tmp_path / "edges.jsonl"
            ),
            "linesbad": golden.capture(
                files.Edgelist.lines, tmp_path / "bad.jsonl"
            ),
            "edgelist": [
                golden.capture(
                    files.Edgelist(time="when").read, tmp_path / "edges.jsonl"
                ),
                golden.capture(files.Edgelist().read, tmp_path / "edges.csv"),
                golden.capture(files.Edgelist().read, tmp_path / "missing.csv"),
            ],
            "link": [
                golden.capture(files.Edgelist().link, records),
                golden.capture(files.Edgelist().link, [{"source": "a"}]),
                golden.capture(
                    files.Edgelist(source="src", target="dst", weight="w").link,
                    [{"src": "a", "dst": "b", "w": 2}],
                ),
            ],
            "identify": [Graphs.plain().identity, Graphs.timed().identity],
            "load": golden.capture(
                lambda: [
                    (
                        graph := dataset.Dataset.load(
                            tmp_path / "edges.jsonl", time_column="when"
                        )
                    ).nodes,
                    graph.edges,
                    graph.directed,
                ]
            ),
        }
        golden.check("elements", observed)


class TestGraph:
    """`dataset`, `structure`, `survey` and `preparation`."""

    def testsurvey(self, golden):
        timed, plain = Graphs.timed(), Graphs.plain()
        observed = {}
        loop = dataset.Dataset.connect(
            [
                elements.Edge(source="a", target="b"),
                elements.Edge(source="c", target="c"),
            ],
            directed=False,
        )
        for name, graph in (("timed", timed), ("plain", plain), ("loop", loop)):
            observed[name] = {
                "dataset": graph,
                "identifiers": graph.identifiers,
                "identity": graph.identity,
                "validate": graph.validate().encode(),
                "valid": [graph.validate().valid, graph.validate().codes],
                "ensure": golden.capture(graph.ensure),
                "prepare": golden.capture(graph.prepare),
                "canonicalize": [
                    graph.canonicalize(edge) for edge in graph.edges[:3]
                ],
                "components": graph.components(),
                "census": graph.census().encode(),
                "inspect": graph.inspect().encode(),
                "tally": graph.tally(),
                "profile": graph.profile().encode(),
                "curate": graph.curate().encode(),
                "timeline": graph.timeline(),
                "findings": golden.capture(
                    graph.findings,
                    graph.profile(),
                    graph.timeline(),
                    {"str:a": 2, "unlabeled": 1},
                ),
            }
        observed["badgraph"] = [
            golden.capture(
                dataset.Dataset.connect,
                [elements.Edge(source="a", target="b")],
                nodes=["a"],
            ),
            golden.capture(dataset.Dataset.connect, [], nodes=[]),
        ]
        golden.check("survey", observed)

    def testpreparation(self, golden):
        timed, plain = Graphs.timed(), Graphs.plain()
        observed = {
            "apportion": [
                dataset.Dataset.apportion((0.8, 0.1, 0.1), count)
                for count in (1, 3, 10, 17)
            ],
            "debut": timed.debut(),
            "chronicle": timed.chronicle(),
            "arrange": [timed.arrange(0), golden.capture(plain.arrange, 1)],
            "induct": [
                timed.induct(seed=1),
                golden.capture(plain.induct, 0.6, 0.2, 0.2, seed=2),
            ],
            "divisions": timed.induct(seed=1).divisions,
            "badinduct": golden.capture(timed.induct, 0.5, 0.5, 0.5),
            "valence": timed.valence(),
            "valenceplain": golden.capture(plain.valence),
            "featurize": [
                dataset.Dataset.featurize(
                    [[1.0, 2.0], [3.0, 6.0]], 2, standardize=False
                ),
                dataset.Dataset.featurize(
                    [[1.0, 2.0], [3.0, 6.0]], 2, standardize=True
                ),
            ],
            "prepare": [
                timed.prepare(),
                golden.capture(plain.prepare, standardize=True),
                timed.prepare(structural=False),
            ],
            "shape": timed.prepare().shape,
            "materialize": timed.prepare().materialize(),
            "limits": [
                golden.capture(timed.prepare, nodes=2),
                golden.capture(timed.prepare, columns=1),
            ],
        }
        golden.check("preparation", observed)
