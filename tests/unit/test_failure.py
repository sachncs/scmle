"""A stored failure keeps its type, message, traceback and causes (ERR-19).

Records used to keep only `"Type: message"`; the child process of a
supervised trial lost its traceback entirely at the process boundary.
"""

import json
from pathlib import Path
import re
import types

import numpy
import pytest
from sklearn import linear_model

from scmle.contracts import errors
from scmle.pipeline import trials
from scmle.runtime import limits

# A home directory on macOS, Linux or Windows.
HOME = re.compile(r"/Users/|/home/|[A-Za-z]:\\+Users", re.IGNORECASE)


class TestFailure:
    """The failure tests."""

    @staticmethod
    def chained():
        """Raises a ValueError caused by a ZeroDivisionError."""
        try:
            1 / 0  # noqa: B018 -- the point is to raise
        except ZeroDivisionError as error:
            raise ValueError("bad input") from error

    @staticmethod
    def explode(argument):
        """Fails inside a supervised child process."""
        raise RuntimeError(f"child failed on {argument}")

    @staticmethod
    def crash(*args, **kwargs):
        """Fails inside scikit-learn, on a missing value."""
        linear_model.LogisticRegression().fit(
            numpy.array([[numpy.nan], [1.0]]), [0, 1]
        )

    def test_a_failure_keeps_its_cause_and_traceback(self):
        with pytest.raises(ValueError) as caught:
            self.chained()
        failure = errors.Failure.of(caught.value)
        assert failure.kind == "ValueError" and failure.message == "bad input"
        assert failure.text == "ValueError: bad input"
        assert failure.causes == ("ZeroDivisionError: division by zero",)
        assert "chained" in failure.trace and "1 / 0" in failure.trace
        assert json.loads(json.dumps(failure.encode())) == {
            "kind": "ValueError",
            "message": "bad input",
            "trace": failure.trace,
            "causes": ["ZeroDivisionError: division by zero"],
        }

    def test_the_trace_is_bounded_to_its_innermost_part(self):
        error = ValueError("x" * (errors.TRACE * 2))
        failure = errors.Failure.of(error)
        assert len(failure.trace) <= errors.TRACE
        assert failure.trace.rstrip().endswith("x")

    def test_a_child_process_failure_reaches_the_parent_with_its_frames(self):
        supervisor = limits.Supervisor(ceiling=30.0, memory=None)
        with pytest.raises(limits.TrialError) as caught:
            supervisor.run(self.explode, "row 7")
        error = caught.value
        assert str(error) == "RuntimeError: child failed on row 7"
        remote = error.details["failure"]
        assert remote["kind"] == "RuntimeError" and "explode" in remote["trace"]
        failure = errors.Failure.of(error)
        assert failure.causes[0] == "RuntimeError: child failed on row 7"
        assert "-- in the child process --" in failure.trace
        assert "explode" in failure.trace

    def test_a_lost_trial_records_its_failure(self):
        class Job:
            trial, model, params, strategy = "t1", "m", {}, "default"

        class Metric:
            name = "accuracy"

        class Payload:
            job, metric = Job(), Metric()

        with pytest.raises(ValueError) as caught:
            self.chained()
        trial = trials.Payload.lose(Payload(), caught.value)
        assert trial.error == "WorkerLost: ValueError: bad input"
        assert trial.failure["causes"] == [
            "ZeroDivisionError: division by zero"
        ]
        assert json.loads(trial.encode()["failure"])["kind"] == "ValueError"

    def test_a_failed_trial_stores_no_absolute_path(self):
        payload = types.SimpleNamespace(
            job=types.SimpleNamespace(
                trial="t1", model="m", params={}, strategy="select", folds=3
            ),
            metric=types.SimpleNamespace(name="roc_auc"),
            folds=[],
            seed=0,
            weighted=False,
            adapter=types.SimpleNamespace(requires=()),
            strategy=types.SimpleNamespace(build=self.crash),
            plan=None,
            task=None,
            featurise=None,
        )
        trial = trials.Payload.evaluate(payload)
        record = json.dumps(trial.encode(), default=str)
        failure = trial.failure
        assert trial.error.startswith("ValueError: Input X contains NaN")
        assert 'File "scmle/pipeline/trials.py"' in failure["trace"]
        assert 'File "tests/unit/test_failure.py"' in failure["trace"]
        assert 'File "sklearn/' in failure["trace"]
        assert str(Path.home()) not in record
        assert str(Path(__file__).resolve().parents[2]) not in record
        assert HOME.search(record) is None
        assert not re.search(r'File "[/\\]|File "[A-Za-z]:', failure["trace"])

    def test_the_redactor_cuts_each_root_and_the_home(self):
        redactor = errors.Redactor(
            roots=["/opt/app", "/opt/app/.venv/lib/site-packages"],
            home="/srv/someone",
        )
        assert redactor.path("/opt/app/scmle/run.py") == "scmle/run.py"
        assert (
            redactor.path("/opt/app/.venv/lib/site-packages/sklearn/base.py")
            == "sklearn/base.py"
        )
        assert redactor.path("/elsewhere/tool.py") == "tool.py"
        assert redactor.path("scmle/run.py") == "scmle/run.py"
        text = (
            'File "/elsewhere/tool.py", line 3, in main\n'
            "OSError: cannot open /srv/someone/data.csv or /opt/app/x.csv"
        )
        assert redactor.text(text) == (
            'File "tool.py", line 3, in main\n'
            "OSError: cannot open ~/data.csv or x.csv"
        )
        assert errors.Redactor(roots=[], home="/").text("/a/b") == "/a/b"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("/Users/ab/x.py", "~/x.py"),
            ("see /Users/ab.", "see ~."),
            ('"/Users/ab"', '"~"'),
            ("/Users/abc/x.py", "/Users/abc/x.py"),
            ("/Users/ab-2/x", "/Users/ab-2/x"),
            ("/Users/ab.cfg", "/Users/ab.cfg"),
        ],
    )
    def test_the_home_is_cut_only_as_a_whole_directory(self, text, expected):
        assert (
            errors.Redactor(roots=[], home="/Users/ab").text(text) == expected
        )

    def test_the_debug_log_carries_no_home_directory(self, caplog):
        home = str(Path.home())
        with caplog.at_level("DEBUG", logger=errors.logger.name):
            try:
                raise ValueError(f"cannot read {home}/data.csv")
            except ValueError as error:
                errors.Failure.of(error)
        assert caplog.records
        assert all(
            home + "/" not in record.getMessage() for record in caplog.records
        )
