"""Documents are ranked within queries, and queries never straddle the split."""

import json

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors


class TestRankingTask:
    """The ranking task tests."""

    @staticmethod
    def corpus(queries=150, per_query=15, seed=0):
        rng = numpy.random.default_rng(seed)
        rows = queries * per_query
        frame = pandas.DataFrame(
            {
                "query": numpy.repeat(
                    [f"q{i}" for i in range(queries)], per_query
                ),
                "match": rng.normal(size=rows),
                "price": rng.normal(size=rows),
            }
        )
        frame["grade"] = numpy.clip(
            numpy.round(1.2 * frame.match + rng.normal(0, 0.6, rows)), 0, 3
        ).astype(int)
        return frame

    @staticmethod
    def run(tmp_path, frame, **kwargs):
        return support.make_project(
            frame,
            "grade",
            task="ranking",
            query="query",
            budget=300,
            directory=tmp_path,
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return self.run(tmp_path_factory.mktemp("ranking"), self.corpus())

    def test_no_query_appears_in_both_development_and_locked_rows(self, result):
        frame = self.corpus()
        manifest = json.loads(
            (result.directory / "validation_manifest.json").read_text()
        )

        development = set(frame["query"].iloc[manifest["training"]])
        locked = set(frame["query"].iloc[manifest["test"]])

        assert result.evaluation["validation"] == "group"
        assert locked and not development & locked

    def test_the_selected_ranker_beats_a_constant_ordering(self, result):
        assert result.evaluation["metrics"]["ndcg"] > 0.6
        baseline = next(t for t in result.trials if t.model == "dummy")
        assert result.evaluation["selected"]["score"] > baseline.score

    def test_the_bundle_orders_rows_within_each_query(self, result):
        frame = self.corpus(5, 10, seed=3).drop(columns="grade")

        ranked = result.bundle.rank(frame, "query")

        assert {"score", "rank"} <= set(ranked.columns)
        for query in ranked["query"].unique():
            block = ranked[ranked["query"] == query]
            assert list(block["rank"]) == list(range(1, len(block) + 1))
            assert block["score"].is_monotonic_decreasing
        assert "query" not in result.bundle.features

    def test_non_integer_relevance_is_refused(self, tmp_path):
        frame = self.corpus(40, 10)
        frame["grade"] = frame["grade"] + 0.5

        with pytest.raises(errors.BlockedError, match="whole numbers"):
            self.run(tmp_path, frame)

    def test_ranking_needs_a_query_column_and_others_forbid_one(self, tmp_path):
        with pytest.raises(ValueError, match=r"data\.query\b"):
            support.make_project(
                self.corpus(10, 5), "grade", task="ranking", directory=tmp_path
            )
        with pytest.raises(ValueError, match=r"data\.query\b"):
            support.make_project(
                self.corpus(10, 5),
                "grade",
                task="regression",
                query="query",
                directory=tmp_path,
            )
