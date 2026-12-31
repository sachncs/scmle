"""The configured AIF360 mitigation is judged with CM13 and logged."""

import json

import numpy
import pandas
import pytest
import support

from scmle.contracts import tasks


def biased(rows=3000, seed=0, shift=1.0):
    rng = numpy.random.default_rng(seed)
    group = rng.choice(["a", "b"], rows)
    skill = rng.normal(size=rows)
    score = skill + numpy.where(group == "b", -shift, 0.0)
    data = pandas.DataFrame(
        {
            "group": group,
            "skill": skill + numpy.where(group == "b", -shift, 0.0),
            "noise": rng.normal(size=rows),
        }
    )
    data["y"] = (score + rng.normal(0, 0.8, rows) > 0).astype(int)
    return data


def run(tmp_path, data, **kwargs):
    kwargs.setdefault("fairness", tasks.Fairness(sensitive=["group"]))
    return support.make_project(
        data,
        "y",
        budget=300,
        directory=tmp_path,
        models=tasks.Candidates(families=["deep_learning"]),
        **kwargs,
    ).run()


MITIGATION = "RejectOptionClassification"
SPEC = tasks.Fairness(sensitive=["group"], mitigation=MITIGATION)


@pytest.fixture(scope="module")
def mitigated(tmp_path_factory):
    return run(tmp_path_factory.mktemp("fair"), biased(), fairness=SPEC)


def test_the_mitigation_and_its_cost_check_are_recorded(mitigated):
    record = mitigated.evaluation["mitigation"]

    assert record["mitigation"] == MITIGATION
    assert record["probe"] == "mitigation_rejection"
    assert record["verdict"]["ids"] == ["CM12"]
    assert record["harm"]["ids"] == ["CM13"]
    assert {record["verdict"]["status"], record["harm"]["status"]} <= {
        "pass",
        "fail",
        "unassessable",
        "truncated",
        "skipped",
    }


def test_the_decision_is_logged_with_both_verdicts(mitigated):
    log = json.loads(
        (mitigated.directory / "diagnostics/decision_log.json").read_text()
    )
    label = f"fairness:{MITIGATION}"

    entries = [o for o in log["outcomes"] if o["technique"] == label]

    assert entries
    assert "mitigation cost (CM13)" in entries[0]["reason"]


def test_an_unknown_mitigation_is_refused_with_the_valid_names(tmp_path):
    spec = tasks.Fairness(sensitive=["group"], mitigation="Thresholds")

    with pytest.raises(ValueError, match="RejectOptionClassification"):
        run(tmp_path, biased(400), fairness=spec)


def test_mitigation_needs_a_sensitive_column(tmp_path):
    with pytest.raises(ValueError, match=r"fairness\.sensitive\b"):
        support.make_project(
            biased(200),
            "y",
            directory=tmp_path,
            fairness={"mitigation": MITIGATION},
        )


def test_nothing_is_changed_unless_asked(tmp_path):
    result = run(tmp_path, biased())

    assert result.evaluation["mitigation"] is None
