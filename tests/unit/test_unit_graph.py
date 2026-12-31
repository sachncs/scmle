"""Behavioural tests for the graph modality."""

from datetime import datetime
from datetime import timedelta
from datetime import timezone
from datetime import UTC

import numpy
import pytest

from scmle.contracts import errors
from scmle.data.modalities.graph import dataset
from scmle.data.modalities.graph import elements
from scmle.data.modalities.graph import evidence
from scmle.data.modalities.graph import files
from scmle.data.modalities.graph import structure


class TestUnitGraph:
    """The unit graph tests."""

    @staticmethod
    def edge(source, target, **kwargs):
        return elements.Edge(source=source, target=target, **kwargs)

    @staticmethod
    def at(day):
        return datetime(2020, 1, day, tzinfo=UTC)

    @staticmethod
    def chain(*pairs, **kwargs):
        return dataset.Dataset.connect(
            [TestUnitGraph.edge(a, b) for a, b in pairs], **kwargs
        )

    def test_a_node_stores_float_features(self):
        node = elements.Node(identifier="a", features=(1, 2.5), label="x")
        assert node.features == (1.0, 2.5)
        assert all(type(value) is float for value in node.features)
        with pytest.raises(errors.InputError, match="non-empty string"):
            elements.Node(identifier=" ")
        with pytest.raises(errors.InputError, match="non-empty string"):
            elements.Node(identifier=1)
        with pytest.raises(errors.KindError, match="numeric"):
            elements.Node(identifier="a", features=("1",))
        with pytest.raises(errors.InputError, match="finite"):
            elements.Node(identifier="a", features=(float("nan"),))

    def test_an_edge_normalises_weight_and_time(self):
        shifted = datetime(2020, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        built = self.edge("a", "b", weight=2, time=shifted)
        assert built.weight == 2.0
        assert type(built.weight) is float
        assert built.time == self.at(1)
        assert built.time.utcoffset() == timedelta(0)

    @pytest.mark.parametrize(
        ("kwargs", "kind", "message"),
        [
            ({"source": ""}, errors.InputError, "source"),
            ({"target": None}, errors.InputError, "target"),
            ({"weight": "1"}, errors.KindError, "weight must be numeric"),
            ({"weight": float("inf")}, errors.InputError, "finite"),
            ({"relation": " "}, errors.InputError, "relation"),
            ({"time": "2020"}, errors.KindError, "datetime"),
            (
                {"time": datetime.fromisoformat("2020-01-01")},
                errors.InputError,
                "aware",
            ),
        ],
    )
    def test_an_edge_rejects_bad_parts(self, kwargs, kind, message):
        arguments = {"source": "a", "target": "b"} | kwargs
        with pytest.raises(kind, match=message):
            elements.Edge(**arguments)

    def test_a_chronology_detects_lookahead(self):
        early, late = (
            self.edge("a", "b", time=self.at(1)),
            self.edge("b", "c", time=self.at(3)),
        )
        fine = elements.Chronology(
            cutoff=self.at(2), past=(early,), edges=(late,)
        )
        assert not fine.lookahead
        assert elements.Chronology(
            cutoff=self.at(2), past=(early, late), edges=()
        ).lookahead
        assert not elements.Chronology(
            cutoff=self.at(3), past=(late,), edges=()
        ).lookahead
        with pytest.raises(errors.InputError, match="cutoff"):
            elements.Chronology(
                cutoff=datetime.fromisoformat("2020-01-01"), past=(), edges=()
            )
        with pytest.raises(errors.InputError, match="train_edges"):
            elements.Chronology(
                cutoff=self.at(1), past=(self.edge("a", "b"),), edges=()
            )
        with pytest.raises(errors.InputError, match="future_edges"):
            elements.Chronology(
                cutoff=self.at(1), past=(), edges=(self.edge("a", "b"),)
            )

    def test_normalize_parses_event_times(self):
        assert elements.Edge.normalize("2020-01-01T00:00:00Z") == self.at(1)
        assert elements.Edge.normalize("2020-01-01T01:00:00+01:00") == self.at(
            1
        )
        assert elements.Edge.normalize(self.at(1)) is not None
        with pytest.raises(elements.TemporalError, match="invalid graph event"):
            elements.Edge.normalize("x")
        with pytest.raises(elements.TemporalError, match="datetime or text"):
            elements.Edge.normalize(5)
        with pytest.raises(elements.TemporalError, match="timezone-aware"):
            elements.Edge.normalize("2020-01-01T00:00:00")

    def test_a_validation_report_summarises_issues(self):
        report = elements.Validation(
            issues=(
                elements.Issue(code="b", message="one", affected=("x",)),
                elements.Issue(code="a", message="two"),
                elements.Issue(code="b", message="three"),
            )
        )
        assert not report.valid
        assert report.codes == ("a", "b")
        assert report.encode() == {
            "valid": False,
            "codes": ["a", "b"],
            "issues": [
                {"code": "b", "message": "one", "affected": ["x"]},
                {"code": "a", "message": "two", "affected": []},
                {"code": "b", "message": "three", "affected": []},
            ],
        }
        error = elements.ValidationError(report)
        assert str(error) == "one; two; three"
        assert error.report is report
        assert elements.Validation(issues=()).valid

    def test_graph_identity_ignores_order_and_direction_when_undirected(self):
        nodes = [elements.Node(identifier="a"), elements.Node(identifier="b")]
        graph = dataset.Dataset
        forward = graph(
            nodes=nodes, edges=(self.edge("a", "b"),), directed=False
        ).identity
        backward = graph(
            nodes=nodes[::-1], edges=(self.edge("b", "a"),), directed=False
        ).identity
        assert forward == backward
        assert len(forward) == 64
        directed = graph(nodes=nodes, edges=(self.edge("a", "b"),)).identity
        assert (
            directed
            != graph(nodes=nodes, edges=(self.edge("b", "a"),)).identity
        )
        assert graph(nodes=nodes, features=("y", "x")).identity == (
            graph(nodes=nodes, features=("x", "y")).identity
        )
        timed = graph(
            nodes=nodes, edges=(self.edge("a", "b", time=self.at(1)),)
        ).identity
        assert timed != directed
        weighted = graph(
            nodes=nodes, edges=(self.edge("a", "b", weight=2),)
        ).identity
        assert weighted != directed

    def test_a_dataset_sorts_and_checks_shapes(self):
        graph = dataset.Dataset(
            nodes=(
                elements.Node(identifier="b", features=(1.0,)),
                elements.Node(identifier="a", features=(2.0,)),
            ),
            edges=(self.edge("b", "a"), self.edge("a", "b")),
            features=("f",),
        )
        assert graph.identifiers == ("a", "b")
        assert [(e.source, e.target) for e in graph.edges] == [
            ("a", "b"),
            ("b", "a"),
        ]
        with pytest.raises(errors.InputError, match="unique"):
            dataset.Dataset(
                nodes=(
                    elements.Node(identifier="a"),
                    elements.Node(identifier="a"),
                )
            )
        with pytest.raises(errors.InputError, match="equal length"):
            dataset.Dataset(
                nodes=(
                    elements.Node(identifier="a", features=(1.0,)),
                    elements.Node(identifier="b", features=(1.0, 2.0)),
                )
            )
        with pytest.raises(errors.InputError, match="feature dimension"):
            dataset.Dataset(
                nodes=(elements.Node(identifier="a", features=(1.0,)),),
                features=("x", "y"),
            )
        with pytest.raises(errors.InputError, match="empty names"):
            dataset.Dataset(features=(" ",))

    def test_connect_derives_nodes_from_endpoints(self):
        graph = self.chain(("b", "c"), ("a", "b"))
        assert graph.identifiers == ("a", "b", "c")
        given = dataset.Dataset.connect(
            [self.edge("a", "b")],
            nodes=["a", elements.Node(identifier="b", label=1)],
        )
        assert given.nodes[1].label == 1
        assert dataset.Dataset.connect([], directed=False).directed is False

    def test_validate_finds_every_structural_issue(self):
        graph = dataset.Dataset.connect(
            [
                self.edge("a", "a"),
                self.edge("a", "z"),
                self.edge("a", "b"),
                self.edge("a", "b", weight=2),
            ],
            nodes=["a", "b"],
        )
        report = graph.validate()
        assert [issue.code for issue in report.issues] == [
            "self_loop",
            "missing_endpoint",
            "duplicate_edge",
        ]
        assert report.issues[1].affected == ("z",)
        assert report.issues[2].message == "edge a->b (default) occurs 2 times"
        with pytest.raises(elements.ValidationError):
            graph.ensure()
        missing_source = dataset.Dataset.connect(
            [self.edge("q", "a")], nodes=["a"]
        )
        assert "source 'q'" in missing_source.validate().issues[0].message

    def test_canonicalize_sorts_endpoints_only_when_undirected(self):
        loose = self.chain(("b", "a"), directed=False)
        assert loose.canonicalize(self.edge("b", "a")) == (
            "a",
            "b",
            "default",
            "",
        )
        strict = self.chain(("b", "a"))
        assert strict.canonicalize(self.edge("b", "a", time=self.at(1))) == (
            "b",
            "a",
            "default",
            "2020-01-01T00:00:00+00:00",
        )
        undirected = self.chain(("a", "b"), ("b", "a"), directed=False)
        assert [i.code for i in undirected.validate().issues] == [
            "duplicate_edge"
        ]

    def test_connected_components_are_weak_and_ordered(self):
        graph = dataset.Dataset.connect(
            [self.edge("c", "d"), self.edge("b", "a"), self.edge("a", "z")],
            nodes=["a", "b", "c", "d", "e"],
        )
        assert graph.components() == (
            frozenset({"a", "b"}),
            frozenset({"c", "d"}),
            frozenset({"e"}),
        )
        assert isinstance(graph, structure.Structure)

    def test_lines_reads_jsonl_objects(self, tmp_path):
        path = tmp_path / "e.jsonl"
        path.write_text(
            '{"source": "a", "target": "b"}\n\n{"source": "b", "target": "c"}\n'
        )
        assert files.Edgelist.lines(path) == [
            {"source": "a", "target": "b"},
            {"source": "b", "target": "c"},
        ]
        path.write_text('{"a": 1}\n[1]\n')
        with pytest.raises(
            elements.ParseError, match="line 2 must be an object"
        ):
            files.Edgelist.lines(path)
        path.write_text("{bad\n")
        with pytest.raises(
            elements.ParseError, match="malformed JSONL at line 1"
        ):
            files.Edgelist.lines(path)
        with pytest.raises(elements.ParseError, match="failed to read"):
            files.Edgelist.lines(tmp_path)

    def test_link_converts_records_with_defaults(self):
        edges = files.Edgelist(time="t").link(
            [
                {"source": 1, "target": 2},
                {
                    "source": "a",
                    "target": "b",
                    "weight": "2.5",
                    "relation": None,
                },
                {"source": "a", "target": "c", "t": "2020-01-01T00:00:00Z"},
            ]
        )
        assert [(e.source, e.target, e.weight, e.relation) for e in edges] == [
            ("1", "2", 1.0, "default"),
            ("a", "b", 2.5, "default"),
            ("a", "c", 1.0, "default"),
        ]
        assert edges[2].time == self.at(1)
        assert edges[0].time is None

    @pytest.mark.parametrize(
        ("record", "message"),
        [
            ({"source": "a"}, "record 1 must contain 'source' and 'target'"),
            ({"source": None, "target": "b"}, "missing endpoint"),
            ({"source": "a", "target": "b", "weight": None}, "invalid weight"),
            (
                {"source": "a", "target": "b", "weight": "x"},
                "non-numeric weight",
            ),
            ({"source": "a", "target": "b", "t": "bad"}, "invalid event time"),
            (
                {"source": "a", "target": "b", "weight": "inf"},
                "invalid edge record 1",
            ),
        ],
    )
    def test_link_rejects_bad_records(self, record, message):
        with pytest.raises(elements.ParseError, match=message):
            files.Edgelist(time="t").link([record])

    def test_edgelist_reads_csv_and_jsonl(self, tmp_path):
        csv = tmp_path / "e.CSV"
        csv.write_text("from,to,w\na,b,2\nb,c,3\n")
        edges = files.Edgelist(source="from", target="to", weight="w").read(csv)
        assert [(e.source, e.target, e.weight) for e in edges] == [
            ("a", "b", 2.0),
            ("b", "c", 3.0),
        ]
        ndjson = tmp_path / "e.ndjson"
        ndjson.write_text('{"source": "a", "target": "b"}\n')
        assert len(files.Edgelist().read(ndjson)) == 1
        with pytest.raises(elements.ParseError, match="not found"):
            files.Edgelist().read(tmp_path / "missing.csv")
        other = tmp_path / "e.txt"
        other.write_text("x")
        with pytest.raises(
            elements.ParseError, match=r"\.csv, \.jsonl, or \.ndjson"
        ):
            files.Edgelist().read(other)
        bad = tmp_path / "bad.csv"
        bad.write_bytes(b"source,target\n\xff\xfe,b\n")
        with pytest.raises(elements.ParseError, match="failed to read CSV"):
            files.Edgelist().read(bad)

    def test_from_edge_file_validates_the_graph(self, tmp_path):
        path = tmp_path / "e.jsonl"
        path.write_text('{"source": "a", "target": "b"}\n')
        graph = dataset.Dataset.load(path)
        assert graph.uri == path.resolve().as_uri()
        assert graph.identifiers == ("a", "b")
        path.write_text('{"source": "a", "target": "a"}\n')
        with pytest.raises(elements.ValidationError, match="self-loop"):
            dataset.Dataset.load(path)

    def test_census_counts_degrees_and_isolated_nodes(self):
        graph = dataset.Dataset.connect(
            [self.edge("a", "b"), self.edge("a", "a")],
            nodes=[
                elements.Node(identifier="a", features=(1.0, 2.0), label=1),
                "b",
                "c",
            ],
        )
        degrees = graph.census()
        assert degrees == evidence.Degrees(
            nodes=3,
            isolated=1,
            labeled=1,
            dimension=2,
            degree_min=0,
            degree_max=2,
            degree_mean=1.0,
        )
        empty = dataset.Dataset().census()
        assert (empty.degree_min, empty.degree_max, empty.degree_mean) == (
            0,
            0,
            0.0,
        )

    def test_profile_edges_counts_duplicates_loops_and_weights(self):
        graph = dataset.Dataset.connect(
            [
                self.edge("a", "b", weight=1),
                self.edge("a", "b", weight=3),
                self.edge("b", "b", weight=5),
            ]
        )
        profile = graph.inspect()
        assert profile == evidence.Connectivity(
            edges=3,
            duplicates=1,
            loops=1,
            weight_min=1.0,
            weight_max=5.0,
            weight_mean=3.0,
        )
        assert graph.tally() == {
            ("a", "b", "default", ""): 2,
            ("b", "b", "default", ""): 1,
        }
        none = dataset.Dataset().inspect()
        assert (none.weight_min, none.weight_max, none.weight_mean) == (
            None,
            None,
            None,
        )

    def test_profile_combines_identity_and_components(self):
        graph = self.chain(("a", "b"), ("c", "d"))
        profile = graph.profile()
        assert profile.identity == graph.identity
        assert profile.components == 2
        record = profile.encode()
        assert record["digests"] == {"graph": graph.identity}
        assert record["components"] == 2
        assert record["node"]["degree"] == {"low": 1, "high": 1, "mean": 1.0}
        assert record["edge"]["weight"] == {
            "low": 1.0,
            "high": 1.0,
            "mean": 1.0,
        }

    def test_timeline_reports_temporal_completeness(self):
        assert dataset.Dataset(
            edges=(
                self.edge("a", "b", time=self.at(2)),
                self.edge("b", "c", time=self.at(1)),
            )
        ).timeline() == {
            "status": "complete",
            "event_time_min": "2020-01-01T00:00:00+00:00",
            "event_time_max": "2020-01-02T00:00:00+00:00",
        }
        mixed = (self.edge("a", "b", time=self.at(1)), self.edge("b", "c"))
        assert dataset.Dataset(edges=mixed).timeline() == {
            "status": "mixed",
            "timed_edge_count": 1,
            "untimed_edge_count": 1,
        }
        absent = dataset.Dataset(edges=(self.edge("a", "b"),)).timeline()
        assert absent == {"status": "absent"}
        assert dataset.Dataset().timeline() == {"status": "absent"}

    def test_curate_reports_findings_in_order(self):
        graph = dataset.Dataset.connect(
            [self.edge("a", "b", time=self.at(1)), self.edge("a", "b")],
            nodes=[elements.Node(identifier="a", label=1), "b", "c"],
        )
        report = graph.curate()
        assert report.modality == "graph"
        assert report.samples == 3
        assert report.dataset_hash == graph.identity
        assert report.profile["node"]["label_counts"] == {
            "int:1": 1,
            "unlabeled": 2,
        }
        assert report.profile["temporal"]["status"] == "mixed"
        assert [f.identifier for f in report.findings] == [
            "quality.graph-mixed-temporal-state",
            "quality.graph-isolated-nodes",
            "quality.graph-no-declared-features",
        ]
        assert [f.identifier for f in report.risk_findings] == [
            "risk.graph-mixed-label-state"
        ]

    def test_curate_flags_duplicate_edges_and_stays_quiet_when_clean(self):
        duplicated = self.chain(("a", "b"), ("a", "b"), feature_names=())
        names = [f.identifier for f in duplicated.curate().findings]
        assert names[0] == "quality.graph-duplicate-edges"
        clean = dataset.Dataset(
            nodes=(
                elements.Node(identifier="a", features=(1.0,)),
                elements.Node(identifier="b", features=(2.0,)),
            ),
            edges=(self.edge("a", "b"),),
            features=("f",),
        )
        report = clean.curate()
        assert report.findings == ()
        assert report.risk_findings == ()

    @pytest.mark.parametrize(
        ("fractions", "count", "expected"),
        [
            ((0.8, 0.1, 0.1), 10, [8, 1, 1]),
            ((0.8, 0.1, 0.1), 100, [80, 10, 10]),
            ((0.8, 0.1, 0.1), 3, [1, 1, 1]),
            ((0.8, 0.1, 0.1), 2, [1, 1, 0]),
            ((0.8, 0.1, 0.1), 0, [0, 0, 0]),
            ((1.0, 0.0, 0.0), 4, [4, 0, 0]),
            ((0.5, 0.5, 0.0), 5, [3, 2, 0]),
            ((0.2, 0.4, 0.4), 1, [0, 1, 0]),
            ((0.6, 0.2, 0.2), 7, [4, 2, 1]),
            ((0.6, 0.2, 0.2), 4, [2, 1, 1]),
            ((0.98, 0.01, 0.01), 5, [3, 1, 1]),
            ((0.6, 0.2, 0.2), 8, [5, 2, 1]),
        ],
    )
    def test_apportion_divides_by_largest_remainder(
        self, fractions, count, expected
    ):
        assert dataset.Dataset.apportion(fractions, count) == expected

    @pytest.mark.parametrize(
        ("count", "expected"), [(10, [8, 1, 1]), (100, [80, 10, 10])]
    )
    def test_apportion_keeps_shares_proportional(self, count, expected):
        assert dataset.Dataset.apportion((0.8, 0.1, 0.1), count) == expected

    def test_induct_withholds_edges_between_partitions(self):
        graph = self.chain(*[(f"n{i}", f"n{i + 1}") for i in range(9)])
        partition = graph.induct(0.8, 0.1, 0.1, seed=4)
        sizes = [len(nodes) for nodes in partition.divisions]
        assert sizes == [8, 1, 1]
        assert partition.seed == 4
        kept = (
            len(partition.train_edges)
            + len(partition.validation_edges)
            + len(partition.test_edges)
        )
        assert kept + len(partition.withheld) == 9
        for retained in partition.train_edges:
            assert retained.source in partition.train_nodes
            assert retained.target in partition.train_nodes
        assert graph.induct(0.8, 0.1, 0.1, seed=4) == partition
        assert list(partition.train_nodes) == sorted(partition.train_nodes)

    def test_induct_rejects_bad_fractions_and_invalid_graphs(self):
        graph = self.chain(("a", "b"))
        with pytest.raises(errors.InputError, match="non-negative"):
            graph.induct(1.1, -0.1, 0.0)
        with pytest.raises(errors.InputError, match="non-negative"):
            graph.induct(float("nan"), 0.0, 0.0)
        with pytest.raises(errors.InputError, match="sum to one"):
            graph.induct(0.5, 0.1, 0.1)
        with pytest.raises(elements.ValidationError):
            self.chain(("a", "a")).induct()

    def test_valence_counts_degrees_and_weights(self):
        graph = dataset.Dataset.connect(
            [
                self.edge("a", "b", weight=2),
                self.edge("b", "c", weight=3),
                self.edge("a", "z"),
            ],
            nodes=["a", "b", "c"],
        )
        assert graph.valence() == {
            "a": [2.0, 0.0, 3.0],
            "b": [1.0, 1.0, 5.0],
            "c": [0.0, 1.0, 3.0],
        }

    def test_featurize_standardizes_columns(self):
        values = dataset.Dataset.featurize(
            [[1.0, 5.0], [3.0, 5.0]], 2, standardize=True
        )
        assert values == ((-1.0, 0.0), (1.0, 0.0))
        raw = dataset.Dataset.featurize([[1.0], [3.0]], 1, standardize=False)
        assert raw == ((1.0,), (3.0,))
        assert dataset.Dataset.featurize([[], []], 0, standardize=True) == (
            (),
            (),
        )
        assert dataset.Dataset.featurize([], 3, standardize=True) == ()
        with pytest.raises(errors.InputError, match="finite"):
            dataset.Dataset.featurize([[numpy.inf]], 1, standardize=False)

    def test_prepare_features_appends_degrees_and_truncates(self):
        graph = dataset.Dataset(
            nodes=(
                elements.Node(identifier="a", features=(1.0,)),
                elements.Node(identifier="b", features=(2.0,)),
            ),
            edges=(self.edge("a", "b", weight=4),),
        )
        prepared = graph.prepare()
        assert prepared.names == (
            "feature_0",
            "out_degree",
            "in_degree",
            "weighted_degree",
        )
        assert prepared.values == ((1.0, 1.0, 0.0, 4.0), (2.0, 0.0, 1.0, 4.0))
        assert prepared.shape == (2, 4)
        assert not prepared.standardized
        small = graph.prepare(nodes=1, columns=2)
        assert small.identifiers == ("a",)
        assert small.values == ((1.0, 1.0),)
        assert small.names == ("feature_0", "out_degree")
        plain = graph.prepare(structural=False)
        assert plain.values == ((1.0,), (2.0,))
        matrix = plain.materialize()
        matrix[0, 0] = 9.0
        assert plain.values[0] == (1.0,)
        bare = self.chain(("a", "b")).prepare(structural=False)
        assert bare.values == ((), ())
        assert bare.names == ()
        with pytest.raises(errors.InputError, match="at least one"):
            graph.prepare(nodes=0)
        with pytest.raises(errors.InputError, match="at least one"):
            graph.prepare(columns=0)
