"""Real transient failures are retried, and only the work that can be (2.6).

ERR-6: only `TransientError`, which nothing raised, was ever retried.
ERR-7: a step whose success record failed to save re-ran its handler.
"""

import errno
import io
import urllib.error

import pytest

from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.storage import retrier


class TestTransient:
    """The transient tests."""

    @staticmethod
    def http(code):
        return urllib.error.HTTPError(
            "http://x", code, "status", {}, io.BytesIO()
        )

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (retry.TransientError("throttled"), True),
            (TimeoutError(), True),
            (ConnectionResetError(), True),
            (OSError(errno.EBUSY, "busy"), True),
            (OSError(errno.EAGAIN, "again"), True),
            (OSError(errno.ENOENT, "missing"), False),
            (OSError(errno.EACCES, "denied"), False),
            (OSError(errno.ENOSPC, "full"), False),
            (http(429), True),
            (http(503), True),
            (http(404), False),
            (urllib.error.URLError(TimeoutError()), True),
            (urllib.error.URLError("bad host"), False),
            (ValueError("bad"), False),
        ],
    )
    def test_failures_are_classified(self, error, expected):
        assert retry.Transience.judge(error) is expected

    def test_the_store_wrapper_retries_a_busy_file(self, tmp_path):
        inner = objectstore.Disk(tmp_path)
        calls = {"n": 0}
        real = inner.put

        def busy(key, data, **options):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.EBUSY, "busy")
            return real(key, data, **options)

        inner.put = busy
        store = retrier.Retrier(
            inner,
            retry.Retries(
                attempts=3,
                base_delay_seconds=0.0,
                factor=1.0,
                max_delay_seconds=0.0,
            ),
            sleep=lambda seconds: None,
        )
        store.put("a", b"1")
        assert calls["n"] == 2 and inner.get("a")[0] == b"1"

    def test_a_succeeded_handler_is_not_run_again_when_its_record_fails_once(
        self,
        tmp_path,
    ):
        from tests.unit import test_workflow

        store = objectstore.Disk(tmp_path / "state")
        clock = test_workflow.Clock()
        recorder = test_workflow.Recorder(clock)
        flow = test_workflow.Workflow.pipeline()
        executor = test_workflow.Workflow.executor_for(
            store, flow, recorder, clock
        )
        real = executor.stash
        failed = {"done": False}

        def flaky(run_id, step, state, **fields):
            first = not failed["done"]
            if state.value == "succeeded" and step.name == "ingest" and first:
                failed["done"] = True
                raise objectstore.TransientError("throttled")
            return real(run_id, step, state, **fields)

        executor.stash = flaky
        executor.start("req-1", "alice")
        assert failed["done"]
        assert recorder.names().count("ingest") == 1
