"""Every record logged while handling a request carries its id (ERR-24)."""

import logging

from scmle.runtime import logs
from scmle.serving.server import handler
from tests.unit.test_serving_contract import ServingContract


class Collect(logging.Handler):
    """Keeps every record it sees."""

    def __init__(self):
        super().__init__()
        self.records = []
        self.addFilter(logs.Stamp())

    def emit(self, record):
        self.records.append(record)


class TestRequestLogging(ServingContract):
    """The request logging tests."""

    def test_a_failing_request_logs_its_request_id(
        self,
        running,
        golden,
        monkeypatch,
    ):
        def broken(request):
            raise RuntimeError("boom")

        monkeypatch.setattr(running, "score", broken)
        collect = Collect()
        handler.logger.addHandler(collect)
        try:
            status = self.call(
                f"{running.address}/predict",
                {"records": golden.records},
                headers={"X-Request-ID": "trace-42"},
            )[0]
        finally:
            handler.logger.removeHandler(collect)
        assert status == 500
        assert collect.records
        assert all(record.request == "trace-42" for record in collect.records)
