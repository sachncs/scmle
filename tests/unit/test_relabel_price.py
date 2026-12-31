"""The judgement of pseudo-labels prices each fold as `cost.Schedule.labelcost` does.

Each fold of `pseudo_labeling.Outcome.judge` fits the plain pipeline and one
self-trained on the fold's rows plus the unlabeled rows, so the check
before a fold prices `foldcost * (2 + unlabeled / fold rows)`, the
per-fold term of `cost.Schedule.labelcost`, not one fold fit.
"""

import types

import pandas
import pytest

from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import profiling
from scmle.preparation import pseudo_labeling
from scmle.preparation import strategies

FOLDS = 5
DEVELOPED = 1000
UNLABELED = 400
FOLD = 2.0


class Governor:
    """Records the seconds each check prices."""

    def __init__(self):
        self.priced = []

    def overdue(self, seconds, keep):
        self.priced.append(seconds)


class TestRelabelPrice:
    """The relabel price tests."""

    @staticmethod
    def board(governor):
        split = types.SimpleNamespace(
            features=pandas.DataFrame({"x": range(DEVELOPED)}),
            target=pandas.Series([0, 1] * (DEVELOPED // 2)),
            manifest=types.SimpleNamespace(folds=[None] * FOLDS),
        )
        metric = types.SimpleNamespace(scorer=lambda positive: None)
        products = {
            labelling.Resolution: types.SimpleNamespace(
                unlabeled=pandas.DataFrame({"x": range(UNLABELED)})
            ),
            profiling.Partition: types.SimpleNamespace(
                split=split,
                task="binary",
                metric=metric,
                profile=types.SimpleNamespace(plan=None),
            ),
            ingestion.Intake: types.SimpleNamespace(
                kind=types.SimpleNamespace(featurise=None)
            ),
        }
        data = types.SimpleNamespace(unlabeled="pseudo_label", confidence=0.9)
        spec = types.SimpleNamespace(
            data=data, validation=types.SimpleNamespace(seed=0)
        )
        return types.SimpleNamespace(
            get=products.__getitem__,
            services=types.SimpleNamespace(
                spec=spec,
                governor=governor,
                registry=types.SimpleNamespace(get=lambda name: None),
            ),
        )

    @pytest.fixture
    def judged(self, monkeypatch):
        """Runs the step with each check called once and the judgement empty."""

        def judge(*args):
            args[-1]()

        monkeypatch.setattr(pseudo_labeling.Outcome, "judge", judge)
        monkeypatch.setattr(
            cost.Schedule, "foldcost", staticmethod(lambda trial: FOLD)
        )
        monkeypatch.setattr(cost.Schedule, "hold", lambda self: 0.0)
        monkeypatch.setattr(
            strategies.Strategy,
            "lookup",
            lambda name: types.SimpleNamespace(build=lambda *a, **k: None),
        )

    def test_a_fold_is_priced_as_a_plain_and_a_self_trained_fit(self, judged):
        governor = Governor()
        selected = types.SimpleNamespace(
            strategy="plain", model="m", params={}, folds=[], seconds=1.0
        )
        assessment.Assessment().pseudolabel(
            self.board(governor), selected, None
        )
        rows = DEVELOPED * (FOLDS - 1) / FOLDS
        assert governor.priced == [pytest.approx(FOLD * (2 + UNLABELED / rows))]
