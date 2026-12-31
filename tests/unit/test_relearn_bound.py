"""The streamed pass ends at the final evaluation's end, one batch past it.

`Remedy.relearn` reads the run's end less the packaging reserve
(`cost.Schedule.hold`) before each batch; once that has passed, the pass ends, the
rows it saw are recorded (`training.streamed`) and the cut is noted
(`forgo`).
"""

import types

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import ingestion

BATCH = 50
BATCHES = 4


class Source:
    """A streamed file of `BATCHES` batches of `BATCH` rows."""

    def __init__(self):
        generator = numpy.random.default_rng(0)
        self.frames = []
        for ignored in range(BATCHES):
            x = generator.normal(size=BATCH)
            self.frames.append(pandas.DataFrame({"x": x, "y": (x > 0) * 1}))
        self.read = 0

    def batches(self):
        for frame in self.frames:
            self.read += 1
            yield frame


class Governor:
    """Seconds left before the run's end, one value per reading."""

    def __init__(self, readings):
        self.readings = list(readings)

    def left(self, phase):
        assert phase == "finish"
        return self.readings.pop(0) if self.readings else -1.0


class Journal:
    """Holds the events and notes the pass records."""

    def __init__(self):
        self.events = []
        self.notes = []

    def emit(self, kind, message, data):
        self.events.append((kind, message, data))

    def forgo(self, work, reason):
        self.notes.append((work, reason))


class TestRelearnBound:
    """The relearn bound tests."""

    @staticmethod
    def board(source, governor):
        data = types.SimpleNamespace(training="stream", target="y")
        validation = types.SimpleNamespace(seed=0, test=0.0)
        spec = types.SimpleNamespace(data=data, validation=validation)
        intake = types.SimpleNamespace(stream=(source, None))
        return types.SimpleNamespace(
            get=lambda kind: intake if kind is ingestion.Intake else None,
            services=types.SimpleNamespace(spec=spec, governor=governor),
            journal=Journal(),
        )

    @staticmethod
    def fitted():
        model = pipeline.Pipeline(
            [
                ("scale", preprocessing.StandardScaler()),
                ("model", linear_model.SGDClassifier(random_state=0)),
            ]
        )
        x = numpy.linspace(-1, 1, 20)
        return model.fit(pandas.DataFrame({"x": x}), (x > 0) * 1)

    @pytest.fixture
    def held(self, monkeypatch):
        monkeypatch.setattr(cost.Schedule, "hold", lambda self: 10.0)

    def test_the_pass_ends_once_the_stage_end_has_passed(self, held):
        source = Source()
        # Before batch 1 and 2 time is left beyond the reserve; before batch 3
        # it is not.
        run = self.board(source, Governor([100.0, 50.0, 5.0]))
        assessment.Assessment().relearn(run, self.fitted())
        assert source.read == 3
        [(kind, ignored, data)] = run.journal.events
        assert kind == "training.streamed"
        assert data["rows"] == 2 * BATCH
        [(work, reason)] = run.journal.notes
        assert work == "relearn"
        assert f"{2 * BATCH} development rows" in reason

    def test_the_pass_reads_every_batch_while_time_is_left(self, held):
        source = Source()
        run = self.board(source, Governor([100.0] * BATCHES))
        assessment.Assessment().relearn(run, self.fitted())
        assert source.read == BATCHES
        [(ignored, ignored, data)] = run.journal.events
        assert data["rows"] == BATCHES * BATCH
        assert not run.journal.notes
