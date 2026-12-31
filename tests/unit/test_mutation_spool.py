"""The metrics spool's batch-size bound, at and below its edge."""

import pytest

from scmle.contracts import errors
from scmle.operations import spool


class TestMutationSpool:
    """The mutation spool tests."""

    @staticmethod
    def send(samples) -> int:
        return len(samples)

    def test_the_default_batch_holds_one_hundred(self, tmp_path) -> None:
        assert spool.Spool(tmp_path / "s.jsonl", self.send).size == 100

    def test_a_batch_of_one_is_allowed(self, tmp_path) -> None:
        assert spool.Spool(tmp_path / "s.jsonl", self.send, 1).size == 1

    def test_an_empty_batch_is_refused_by_name(self, tmp_path) -> None:
        with pytest.raises(errors.InputError, match=r"^size must be positive$"):
            spool.Spool(tmp_path / "s.jsonl", self.send, 0)
