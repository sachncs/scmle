"""Training and selection products have a JSON form free of fitted models."""

import dataclasses
import json

from scmle.contracts import experiments
from scmle.pipeline import products
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training


class Fitted:
    """Stands in for a fitted model: it has no JSON form."""


class TestMergeProducts:
    """The merge products tests."""

    @staticmethod
    def trial(seconds=0.5):
        return experiments.Trial(
            "trial_001",
            "logistic",
            experiments.Termination.OK,
            "roc_auc",
            0.75,
            0.01,
            [0.74, 0.76],
            seconds=seconds,
        )

    @staticmethod
    def search():
        return training.Search(
            trials=[TestMergeProducts.trial()],
            outcomes=[
                experiments.Decision(
                    technique="logistic",
                    action=experiments.Edict.INCLUDE,
                    reason="fits the budget",
                )
            ],
            counter=1,
            skipped=[{"stage": "training", "reason": "budget"}],
        )

    def test_a_search_is_rebuilt_from_its_json_record(self):
        made = self.search()
        record = json.loads(json.dumps(made.record()))
        rebuilt = training.Search.rebuild(record)
        assert rebuilt is not None
        assert rebuilt.record() == made.record()
        assert rebuilt.outcomes[0].action is experiments.Edict.INCLUDE
        assert rebuilt.trials[0].seconds == 0.5
        assert made.text() is not None

    def test_a_search_rebuild_refuses_what_is_not_a_record(self):
        assert training.Search.rebuild(["not", "a", "record"]) is None

    @staticmethod
    def choice(refit):
        return selecting.Choice(
            selected=TestMergeProducts.trial(),
            refits={"trial_001": refit},
            front=None,
            ledger=None,
            outcomes=[],
            skipped=[],
        )

    def test_a_choice_is_digested_without_its_refits(self):
        # a refit is a cache the final evaluation remakes, made or not by the
        # time left, so neither its bytes nor its id name the choice
        summary = self.choice(Fitted()).summary()
        assert "refits" not in summary
        first = products.Canon(value=self.choice(Fitted()).summary()).digest()
        second = products.Canon(value=self.choice(Fitted()).summary()).digest()
        unfitted = dataclasses.replace(self.choice(Fitted()), refits={})
        assert (
            first == second == products.Canon(value=unfitted.summary()).digest()
        )
