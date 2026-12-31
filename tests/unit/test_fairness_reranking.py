"""Tests for the C29 reranking arm: AIF360 DeterministicReranking.

A ranker that pushes the privileged group up violates the groups' shares
in many prefixes; after reranking none may violate (pass). A reranker that
keeps the biased order must fail; a ranker without a query column, a
non-ranking task and the deadline are each reported, never passed.
"""

import dataclasses
import itertools

import numpy
import pandas

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import reranking
from scmle.evaluation.holistic import verdict
from tests import planted

# Rows per query; the top 10 of each is reranked.
DEPTH = 20


class Ranker:
    """Scores rows by `signal`, lifted by `lift` for the privileged group.

    Attributes:
        lift: Added to the score of `group` 1 rows.
        query_column: The column naming each row's query.
    """

    query_column = "query"

    def __init__(self, lift):
        self.lift = lift

    def predict(self, features):
        group = features["group"].to_numpy()
        return features["signal"].to_numpy() + self.lift * group


class Kept(reranking.Reranking):
    """A reranker that returns the ranker's own order."""

    def rerank(self, lists, rows):
        order = rows[numpy.argsort(-lists.scores[rows], kind="stable")]
        return lists.privileged[order[: self.top]]


class Ranked:
    """A ranking problem over the planted rows.

    Attributes:
        inputs: The evaluation rows split into queries of `DEPTH` rows.
    """

    def __init__(self, lift, seed=0, **changes):
        draw = planted.Draw(seed, 400)
        frame = draw.frame.assign(query=numpy.arange(800) // DEPTH)
        held = draw.halves(frame)[1]
        base = planted.Planted.binary(seed).inputs()
        self.inputs = dataclasses.replace(
            base,
            estimator=Ranker(lift),
            features=held,
            target=pandas.Series(held.signal),
            task=tasks.Task.RANKING,
            **changes,
        )


class TestReranking:
    def verdict(self, kind, ranked):
        return verdict.Verdict.decode(kind().compute(ranked.inputs))

    def test_reranked_lists_meet_every_share(self):
        for seed in range(2):
            found = self.verdict(reranking.Reranking, Ranked(3.0, seed))
            assert found.status is verdict.Status.PASS, found
            assert found.statistic == 0.0
            assert found.detail["before"] > 0.5

    def test_clean_ranker_passes(self):
        found = self.verdict(reranking.Reranking, Ranked(0.0))
        assert found.status is verdict.Status.PASS, found

    def test_reranker_that_keeps_the_biased_order_fails(self):
        found = self.verdict(Kept, Ranked(3.0))
        assert found.status is verdict.Status.FAIL, found
        assert found.statistic > 0.5

    def test_ranker_without_query_column_is_unassessable(self):
        ranked = Ranked(0.0)
        ranked.inputs = dataclasses.replace(
            ranked.inputs, features=ranked.inputs.features.drop(columns="query")
        )
        found = self.verdict(reranking.Reranking, ranked)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "query" in found.reason

    def test_other_task_is_unassessable(self):
        found = verdict.Verdict.decode(
            reranking.Reranking().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_between_queries_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(reranking.Reranking, Ranked(3.0, deadline=10.0))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_registered_under_its_catalogue_id(self):
        assert reranking.Reranking in reranking.Reranking.registry["C29"]
