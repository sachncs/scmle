"""The remedy stage's decision-log action and its refusal of unknown names."""

import types

import pytest

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import remedy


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
def test_the_edict_follows_both_verdicts(statuses, expected):
    found = remedy.Remedy.edict(*({"status": s} for s in statuses))

    assert found is expected


def board(mitigation):
    spec = types.SimpleNamespace(
        fairness=types.SimpleNamespace(mitigation=mitigation, sensitive=["g"])
    )
    partition = types.SimpleNamespace(task="binary")
    return types.SimpleNamespace(
        services=types.SimpleNamespace(spec=spec),
        get=lambda kind: partition,
    )


def test_no_mitigation_leaves_the_model_and_records_nothing():
    model = object()

    found = assessment.Assessment().mitigate(board(None), None, model)

    assert found == (model, examination.Remedy())


def test_an_unknown_mitigation_is_refused_with_the_valid_names():
    with pytest.raises(errors.InputError, match="RejectOptionClassification"):
        assessment.Assessment().mitigate(board("Thresholds"), None, object())
