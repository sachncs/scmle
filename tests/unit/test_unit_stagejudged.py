"""The search, selection and final evaluation return frozen products.

Each stage runs on fake services (no run directory, a governor with a fixed
number of seconds left) and a fake board holding stand-ins for the products
it reads, and returns its product without setting anything on the board;
the product's `apply` holds it there by type.
"""

import dataclasses
import json
import threading
import types

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import experiments
from scmle.contracts import tasks
import scmle.decision.threshold
from scmle.models import thresholds
from scmle.pipeline import journal
from scmle.pipeline import kinds
from scmle.pipeline import products
from scmle.pipeline import stacking
from scmle.pipeline import strategist
from scmle.pipeline import trials
from scmle.pipeline import tuning
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training


def trial(name, score=0.5, seconds=1.0):
    return experiments.Trial(
        f"t-{name}",
        name,
        experiments.Termination.OK,
        "accuracy",
        score,
        0.0,
        [score] * 5,
        seconds,
        params={},
        strategy="default",
    )


class Governor:
    """Leaves `seconds` before the finish and has its reserve provisioned."""

    def __init__(self, seconds=1000.0):
        self.seconds = seconds
        self.reserve = types.SimpleNamespace(
            shape=(1, 1), parts={}, admit=lambda prepared: None
        )

    def overdue(self, seconds, keep=0.0):
        left = self.seconds - keep
        return f"needs {seconds} s" if seconds > left else None

    def left(self, phase):
        return self.seconds


def fake(ranked=(), pareto=False, unlabeled="none"):
    """Fake services: the spec's sections the stages read, and no store."""
    spec = types.SimpleNamespace(
        selection=types.SimpleNamespace(
            size=None,
            latency=None,
            headroom=1.0,
            pareto=pareto,
            depth=3,
            slack=0.0,
        ),
        data=types.SimpleNamespace(
            baseline=None,
            comparator=None,
            unlabeled=unlabeled,
        ),
        validation=types.SimpleNamespace(seed=0),
    )
    return types.SimpleNamespace(
        spec=spec,
        governor=Governor(),
        policy=types.SimpleNamespace(
            description="best mean", rank=lambda *args: list(ranked)
        ),
        registry=None,
        check=lambda: None,
        elapsed=lambda: 0.0,
    )


def board(given, held=None):
    """A board stand-in: the services, an unpersisted journal, products."""
    made = dict(held or {})
    return types.SimpleNamespace(
        services=given,
        journal=journal.Journal(given.spec, None, None, None),
        made=made,
        get=made.__getitem__,
        find=made.get,
    )


def partition():
    """A partition stand-in: five folds and a metric where more is better."""
    return types.SimpleNamespace(
        split=types.SimpleNamespace(
            manifest=types.SimpleNamespace(folds=[([0], [1])] * 5)
        ),
        metric=types.SimpleNamespace(maximize=True),
    )


class Runner:
    """Runs a chunk of candidates instantly, each as an OK trial."""

    workers = 2

    def __init__(self, board, partition, featurise=None):
        self.board = board
        self.partition = partition
        self.featurise = featurise

    def dispatch(self, jobs, first):
        return [
            dataclasses.replace(trial(job.model), identifier=job.trial)
            for job in jobs
        ]


class Idle:
    """A search after the candidates that adds nothing."""

    def __init__(self, board, runner):
        self.board = board

    def search(self, done):
        return None

    def tune(self, done):
        return None


@pytest.fixture
def searched(monkeypatch):
    monkeypatch.setattr(trials, "Runner", Runner)
    monkeypatch.setattr(strategist, "Strategist", Idle)
    monkeypatch.setattr(tuning, "Tuner", Idle)
    monkeypatch.setattr(stacking, "Stacker", Idle)
    blueprint = types.SimpleNamespace(
        plan=types.SimpleNamespace(candidates=["a", "b", "c"])
    )
    held = board(
        fake(),
        {
            planning.Blueprint: blueprint,
            profiling.Partition: partition(),
            ingestion.Intake: types.SimpleNamespace(kind=kinds.TABULAR),
        },
    )
    return held, training.Training().execute(held)


def test_the_search_is_a_copy_of_the_journal_after_training(searched):
    held, made = searched
    assert isinstance(made, training.Search)
    assert [t.identifier for t in made.trials] == [
        "trial_001",
        "trial_002",
        "trial_003",
    ]
    assert made.trials == held.journal.trials
    assert made.trials is not held.journal.trials
    assert made.counter == held.journal.counter == 3
    assert made.outcomes == [] and made.skipped == []
    held.journal.forgo("tuning", "late")
    assert made.skipped == []


def test_the_search_is_frozen(searched):
    with pytest.raises(dataclasses.FrozenInstanceError):
        searched[1].counter = 0


def test_the_selection_returns_its_choice_and_sets_nothing():
    ranked = [trial("best", 0.9), trial("next", 0.8)]
    held = board(
        fake(ranked),
        {
            profiling.Partition: partition(),
            exploration.Claims: exploration.Claims(),
        },
    )
    before = dict(held.made)
    made = selecting.Selection().execute(held)
    assert made == selecting.Choice(
        selected=ranked[0],
        refits={},
        front=None,
        ledger=None,
        outcomes=[],
        skipped=[],
    )
    assert held.made == before


@dataclasses.dataclass(frozen=True)
class Escrow:
    sealed: bool
    subject: object = None


@pytest.mark.parametrize("coverage", [True, False])
def test_a_pending_confirmation_waits_or_concludes(monkeypatch, coverage):
    concluded = []
    monkeypatch.setattr(
        profiling.Profiling,
        "conclude",
        lambda self, board, pending, subject: concluded.append(pending),
    )
    pending = Escrow(coverage, subject="stale")
    claims = exploration.Claims(pending=pending)
    held = board(
        fake([trial("best")]),
        {profiling.Partition: partition(), exploration.Claims: claims},
    )
    made = selecting.Selection().execute(held)
    if coverage:
        assert made.ledger == Escrow(True, None)
        assert concluded == []
    else:
        assert made.ledger is None
        assert concluded == [pending]
    assert held.get(exploration.Claims).pending is pending


@pytest.mark.parametrize(
    "part",
    [
        examination.Pseudolabels(record={"used": True}),
        examination.Remedy(record={"applied": False}),
        examination.Decision(
            threshold={"threshold": 0.4}, benefit=None, claim="abc"
        ),
        examination.Readings(
            scores=pandas.Series([0.2]), diagnostics={"calibration": {}}
        ),
    ],
)
def test_each_part_is_held_by_its_type(part):
    held = types.SimpleNamespace(made={})
    part.apply(held)
    assert held.made == {type(part): part}
    assert isinstance(part, products.Derived)
    assert examination.Readings().diagnostics == {}


def test_a_part_is_digested_by_its_fields(tmp_path):
    path = tmp_path / "part.product"
    first = examination.Remedy(record={"applied": True}).save(path)
    assert first == examination.Remedy(record={"applied": True}).save(path)
    assert first != examination.Remedy(record={"applied": False}).save(path)
    assert not path.exists()


def exam(**parts):
    features = pandas.DataFrame({"a": [1.0, 2.0]})
    return assessment.Exam(
        evaluation={"metrics": {"accuracy": 1.0}},
        pipeline="fitted",
        shipped="served",
        rows=(features, pandas.Series([0, 1])),
        **parts,
    )


def test_the_exam_holds_itself_and_each_part():
    made = exam(
        pseudolabels=examination.Pseudolabels(record={"used": False}),
        decision=examination.Decision(claim="abc"),
    )
    held = types.SimpleNamespace(made={})
    made.apply(held)
    assert held.made == {
        assessment.Exam: made,
        examination.Pseudolabels: made.pseudolabels,
        examination.Remedy: examination.Remedy(),
        examination.Decision: examination.Decision(claim="abc"),
        examination.Readings: examination.Readings(),
    }


def test_the_exam_digest_is_the_evaluation_and_the_opening(tmp_path):
    expected = products.Canon.checksum(
        json.dumps(
            {"evaluation": {"metrics": {"accuracy": 1.0}}, "opened": True},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    path = tmp_path / "exam.product"
    assert exam().save(path) == expected
    assert exam(remedy=examination.Remedy(record={"applied": True})).save(
        path
    ) == (expected)


class Segmented:
    """A group-threshold model that predicts one class for group `x`."""

    classes_ = numpy.array([0, 1])
    assigner = types.SimpleNamespace(
        assign=lambda column: pandas.Series(column.to_numpy())
    )

    def __init__(self, flip):
        self.flip = flip

    def predict(self, features):
        return numpy.where(features["g"] == "x", 1 - self.flip, self.flip)


def test_corroborating_returns_a_new_remedy_with_the_released_rows():
    record = {
        "applied": True,
        "column": "g",
        "criterion": "demographic_parity",
    }
    remedy = examination.Remedy(record=record)
    features = pandas.DataFrame({"g": ["x", "x", "y", "y"]})
    target = pandas.Series([1, 0, 1, 0])
    stage = assessment.Assessment()
    made = stage.corroborate(
        remedy, Segmented(0), Segmented(1), features, target
    )
    assert remedy.record == record
    assert list(made.record) == [*record, "locked_rows"]
    assert made.record["locked_rows"]["rows"] == len(features)
    skipped = examination.Remedy(record={"applied": False})
    assert stage.corroborate(skipped, None, None, features, target) is skipped
    assert stage.corroborate(
        examination.Remedy(), None, None, features, target
    ) == (examination.Remedy())


def test_no_pseudolabels_are_judged_unless_asked():
    resolution = types.SimpleNamespace(unlabeled=pandas.DataFrame())
    held = board(fake(unlabeled="none"), {labelling.Resolution: resolution})
    stage = assessment.Assessment()
    made = stage.pseudolabel(held, trial("m"), "fitted")
    assert made == ("fitted", examination.Pseudolabels())


def development(rows=200):
    rng = numpy.random.default_rng(0)
    features = pandas.DataFrame({"a": rng.normal(size=rows)})
    target = pandas.Series(
        (features.a + rng.normal(scale=1.0, size=rows) > 0.5).astype(int)
    )
    positions = numpy.arange(rows)
    folds = [
        (positions[positions % 4 != k], positions[positions % 4 == k])
        for k in range(4)
    ]
    return features, target, folds


@pytest.mark.parametrize("objective", ["f1", "cost"])
def test_the_threshold_is_chosen_on_development_rows_only(objective):
    features, target, folds = development()
    fitted = linear_model.LogisticRegression().fit(features, target)
    settings = tasks.Threshold(
        objective=objective,
        alarm=1.0,
        miss=4.0,
    )
    built = []

    def build():
        built.append(1)
        return linear_model.LogisticRegression()

    chooser = scmle.decision.threshold.Chooser(
        fitted=fitted, charter=None, seed=0
    )
    wrapped, description = chooser.choose(
        build, (features, target), folds, settings
    )
    assert len(built) == len(folds)
    probabilities, positions = thresholds.Folds(pairs=folds).heldout(
        linear_model.LogisticRegression, features, target
    )
    measure = thresholds.Objective.named(objective, alarm=1.0, miss=4.0)
    cut, score = measure.argmax(
        probabilities, (target.iloc[positions] == 1).to_numpy()
    )
    assert description == {
        "objective": objective,
        "threshold": cut,
        "validation_score": score,
        "validation_rows": len(features),
    }
    assert isinstance(wrapped, thresholds.Classifier)


def test_the_journal_copy_holds_the_lock():
    given = fake()
    record = journal.Journal(given.spec, None, None, None)
    held = threading.Event()
    release = threading.Event()

    def hold():
        with record.lock:
            held.set()
            release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    held.wait(5)
    copied = []
    reader = threading.Thread(
        target=lambda: copied.append(training.Search.copy(record))
    )
    reader.start()
    reader.join(0.2)
    assert copied == []
    release.set()
    worker.join()
    reader.join(5)
    assert copied[0].counter == 0
