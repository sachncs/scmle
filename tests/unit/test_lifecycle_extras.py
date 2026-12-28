"""Shadow evaluation, A/B analysis and rollback with small real bundles."""

import numpy
import pandas
import pytest

from scmle.artifacts import bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.governance.registry
import scmle.models.registry
from scmle.monitoring import abtest
from scmle.monitoring import shadow
from scmle.operations import lifecycle
from scmle.preparation import preprocessing

PLAN = data.Blueprint(numeric=("a", "b"), categorical=())
MODELS = scmle.models.registry.Catalog.stock()
APPROVAL_KEY = "promotion-review-key"


def traffic(rows=600, seed=0, flip=False):
    rng = numpy.random.default_rng(seed)
    frame = pandas.DataFrame(
        {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
    )
    signal = frame.a + 0.3 * frame.b + rng.normal(0, 0.5, rows)
    frame["y"] = ((-signal if flip else signal) > 0).astype(int)
    return frame


def bundle_of(name, frame):
    features = frame.drop(columns="y")
    fitted = (
        preprocessing.Candidate(plan=PLAN)
        .instantiate(MODELS.get(name), tasks.Task.BINARY, 0)
        .fit(features, frame.y)
    )
    return bundle.Bundle.create(
        fitted, PLAN, features, "y", "binary_classification", "roc_auc", name
    )


def sanction(record):
    return scmle.governance.registry.Sanction(
        model=record.model,
        version=record.version,
        content=record.content_id,
        reviewer="unit-reviewer",
        decision=scmle.governance.registry.Verdict.APPROVED,
        reason="verified unit fixture",
        evidence=("unit-evidence.json",),
        approved="2026-10-20T00:00:00+00:00",
    ).sign(APPROVAL_KEY)


@pytest.fixture(scope="module")
def good():
    return bundle_of("logistic_regression", traffic())


@pytest.fixture(scope="module")
def weak():
    return bundle_of("decision_tree", traffic(120, seed=5))


def test_shadow_serves_the_champion_and_measures_disagreement(good, weak):
    evaluator = shadow.Understudy(good, weak)
    rows = traffic(400, seed=2).drop(columns="y")

    served = evaluator.observe(rows)

    assert (served == good.predict(rows)).all()
    agreement = evaluator.agreement()
    assert agreement.rows == 400 and 0.0 < agreement.disagreement < 1.0
    assert agreement.gap > 0


def test_shadow_settles_with_the_known_outcomes(good, weak):
    evaluator = shadow.Understudy(good, weak)
    fresh = traffic(500, seed=3)
    evaluator.observe(fresh.drop(columns="y"))

    comparison = evaluator.settle(fresh.y)

    assert comparison.decision == "keep"  # The weak challenger is not better.
    assert comparison.champion > comparison.challenger


def test_an_empty_shadow_has_nothing_to_report(good, weak):
    with pytest.raises(errors.ConfigError, match="nothing"):
        shadow.Understudy(good, weak).agreement()


def arm_of(model, frame):
    features = frame.drop(columns="y")
    return abtest.Arm(
        predictions=numpy.asarray(model.predict(features)),
        outcomes=frame.y.to_numpy(),
        probabilities=numpy.asarray(model.predict_proba(features)),
        classes=numpy.asarray(model.classes),
    )


def test_a_clearly_better_treatment_is_adopted(good, weak):
    control = arm_of(weak, traffic(1500, seed=10))
    treatment = arm_of(good, traffic(1500, seed=11))

    result = abtest.Comparison.compare(
        tasks.Task.BINARY, "roc_auc", control, treatment
    )

    assert result.decision == "adopt" and result.interval[0] > 0


def test_a_clearly_worse_treatment_is_kept_out(good, weak):
    control = arm_of(good, traffic(1500, seed=12))
    treatment = arm_of(weak, traffic(1500, seed=13))

    result = abtest.Comparison.compare(
        tasks.Task.BINARY, "roc_auc", control, treatment
    )

    assert result.decision == "keep" and result.interval[1] < 0


def test_identical_models_are_inconclusive(good):
    control = arm_of(good, traffic(1200, seed=14))
    treatment = arm_of(good, traffic(1200, seed=15))

    result = abtest.Comparison.compare(
        tasks.Task.BINARY, "roc_auc", control, treatment
    )

    assert result.decision == "inconclusive"


def test_too_few_requests_never_decide(good, weak):
    control = arm_of(weak, traffic(60, seed=16))
    treatment = arm_of(good, traffic(60, seed=17))

    result = abtest.Comparison.compare(
        tasks.Task.BINARY, "roc_auc", control, treatment
    )

    assert result.decision == "inconclusive"


def registry_with(tmp_path, first, second):
    store = scmle.governance.registry.Registry(tmp_path / "registry")
    manager = lifecycle.Maintainer(store, "m", str(tmp_path / "work"))
    for index, model in enumerate((first, second), start=1):
        directory = model.save(tmp_path / f"export{index}")
        record = store.register("m", directory, trusted=True)
        store.promote(
            "m",
            record.version,
            approval=sanction(record),
            signing_key=APPROVAL_KEY,
        )
    return store, manager


def test_a_clearly_worse_new_champion_is_rolled_back(good, tmp_path):
    # Enforces docs/WHEN_THINGS_GO_WRONG.md:576.
    # Enforces website/src/learn/when-things-go-wrong.html:239-240.
    broken = bundle_of("logistic_regression", traffic(seed=0, flip=True))
    store, manager = registry_with(tmp_path, good, broken)
    fresh = traffic(1200, seed=20)

    outcome = manager.revertible(
        fresh,
        "y",
        approval=sanction(store.resolve("m", 1)),
        signing_key=APPROVAL_KEY,
    )

    assert outcome.reverted and outcome.restored == 1
    assert store.resolve("m").version == 1
    actions = [
        line
        for line in (store.root / scmle.governance.registry.AUDIT_FILE)
        .read_text()
        .splitlines()
        if "rollback_check" in line
    ]
    assert actions and '"rolled_back": true' in actions[0]


def test_a_clearly_worse_new_champion_waits_for_approval(good, tmp_path):
    broken = bundle_of("logistic_regression", traffic(seed=0, flip=True))
    store, manager = registry_with(tmp_path, good, broken)

    outcome = manager.revertible(traffic(1200, seed=20), "y")

    assert not outcome.reverted
    assert outcome.restored is None
    assert "requires independent approval" in outcome.reason
    assert store.resolve("m").version == 2


def test_a_new_champion_that_holds_up_stays(good, tmp_path):
    # Enforces docs/WHEN_THINGS_GO_WRONG.md:576.
    # Enforces website/src/learn/when-things-go-wrong.html:239-240.
    same = bundle_of("logistic_regression", traffic(seed=1))
    store, manager = registry_with(tmp_path, good, same)

    outcome = manager.revertible(
        traffic(1200, seed=21),
        "y",
        lifecycle.Trigger(tolerance=0.02),
    )

    assert not outcome.reverted and store.resolve("m").version == 2


def test_nothing_to_roll_back_to_or_too_little_evidence(good, tmp_path):
    store = scmle.governance.registry.Registry(tmp_path / "registry")
    manager = lifecycle.Maintainer(store, "m", str(tmp_path / "work"))
    record = store.register("m", good.save(tmp_path / "e"), trusted=True)
    store.promote(
        "m",
        record.version,
        approval=sanction(record),
        signing_key=APPROVAL_KEY,
    )

    assert "no previous" in manager.revertible(traffic(300), "y").reason
    second = store.register(
        "m",
        bundle_of("decision_tree", traffic(100, seed=9)).save(tmp_path / "f"),
        trusted=True,
    )
    store.promote(
        "m",
        second.version,
        approval=sanction(second),
        signing_key=APPROVAL_KEY,
    )
    assert "fewer than" in manager.revertible(traffic(20), "y").reason


def test_a_rollback_that_is_refused_is_not_audited_as_rolled_back(
    good, tmp_path
):
    broken = bundle_of("logistic_regression", traffic(seed=0, flip=True))
    store, manager = registry_with(tmp_path, good, broken)
    with pytest.raises(errors.ArtifactError):
        manager.revertible(
            traffic(1200, seed=20),
            "y",
            approval=sanction(store.resolve("m", 1)),
            signing_key="wrong-key",
        )
    assert store.resolve("m").version == 2
    lines = [
        line
        for line in (store.root / scmle.governance.registry.AUDIT_FILE)
        .read_text()
        .splitlines()
        if "rollback_check" in line
    ]
    assert len(lines) == 1 and '"rolled_back": false' in lines[0]
