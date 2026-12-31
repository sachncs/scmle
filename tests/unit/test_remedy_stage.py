"""The remedy stage's decision-log action and its refusal of unknown names."""

import types

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import remedy
from scmle.preparation import strategies


class Fitted:
    """A stand-in candidate: building and fitting return itself."""

    def build(self, *args, **kwargs):
        return self

    def fit(self, features, target):
        return self


class TestRemedyStage:
    """The remedy stage tests."""

    @pytest.mark.parametrize(
        ("statuses", "expected"),
        [
            (("pass", "pass"), experiments.Edict.INCLUDE),
            (("pass", "fail"), experiments.Edict.REJECT),
            (("unassessable", "fail"), experiments.Edict.REJECT),
            (("pass", "unassessable"), experiments.Edict.DEFER),
            (("truncated", "pass"), experiments.Edict.DEFER),
        ],
    )
    def test_the_edict_follows_both_verdicts(self, statuses, expected):
        found = remedy.Remedy.edict(*({"status": s} for s in statuses))

        assert found is expected

    @staticmethod
    def board(mitigation):
        spec = types.SimpleNamespace(
            fairness=types.SimpleNamespace(
                mitigation=mitigation, sensitive=["g"]
            )
        )
        partition = types.SimpleNamespace(task="binary")
        return types.SimpleNamespace(
            services=types.SimpleNamespace(spec=spec),
            get=lambda kind: partition,
        )

    def test_no_mitigation_leaves_the_model_and_records_nothing(self):
        model = object()

        found = assessment.Assessment().mitigate(self.board(None), None, model)

        assert found == (model, examination.Remedy())

    def test_an_unknown_mitigation_is_refused_with_the_valid_names(self):
        with pytest.raises(
            errors.InputError, match="RejectOptionClassification"
        ):
            assessment.Assessment().mitigate(
                self.board("Thresholds"), None, object()
            )

    @staticmethod
    def folded(strategy, custody=None):
        rows = 12
        features = pandas.DataFrame(
            {
                "entity": numpy.repeat(numpy.arange(4), 3),
                "g": numpy.tile([0, 1], 6),
                "x": numpy.arange(rows, dtype=float),
            }
        )
        split = types.SimpleNamespace(
            manifest=types.SimpleNamespace(
                folds=[(numpy.arange(6), numpy.arange(6, rows))],
                strategy=strategy,
            ),
            features=features,
            target=pandas.Series(numpy.tile([0, 1], 6)),
        )
        partition = types.SimpleNamespace(
            split=split,
            task="binary",
            metric=None,
            profile=types.SimpleNamespace(plan=None),
        )
        intake = types.SimpleNamespace(
            kind=types.SimpleNamespace(featurise=None)
        )
        spec = types.SimpleNamespace(
            fairness=types.SimpleNamespace(sensitive=["g"]),
            validation=types.SimpleNamespace(seed=0),
            data=types.SimpleNamespace(group="entity"),
        )
        found = {profiling.Partition: partition, ingestion.Intake: intake}
        return types.SimpleNamespace(
            services=types.SimpleNamespace(
                spec=spec, registry=types.SimpleNamespace(get=lambda name: None)
            ),
            get=found.__getitem__,
            find=lambda kind: custody,
        )

    @pytest.mark.parametrize(
        ("strategy", "custody", "grouped", "temporal"),
        [
            ("group", None, True, False),
            ("stratified", types.SimpleNamespace(column="entity"), True, False),
            ("temporal", None, False, True),
            ("stratified", None, False, False),
        ],
    )
    def test_the_bench_resamples_as_the_split_does(
        self, strategy, custody, grouped, temporal, monkeypatch
    ):
        monkeypatch.setattr(
            strategies.Strategy,
            "lookup",
            classmethod(lambda cls, name: Fitted()),
        )
        selected = types.SimpleNamespace(strategy="plain", model="m", params={})

        found = assessment.Assessment().bench(
            self.folded(strategy, custody), selected
        )

        assert found.temporal is temporal
        if grouped:
            assert found.groups.tolist() == [2, 2, 2, 3, 3, 3]
        else:
            assert found.groups is None
