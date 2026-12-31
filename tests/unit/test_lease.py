"""Run leases: fences rise across release; holders differ by token."""

import json

import pytest

from scmle.storage import objectstore
from scmle.workflow import definition
from scmle.workflow.executor import failures
from scmle.workflow.executor import runs

LOCK = "workflows/flow/runs/r1/lock"
RECORD = "workflows/flow/runs/r1/run.json"


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class TestLease:
    """The lease tests."""

    @pytest.fixture
    def store(self, tmp_path):
        return objectstore.Disk(tmp_path / "state")

    @pytest.fixture
    def clock(self):
        return Clock()

    @staticmethod
    def build(store, clock, owner="executor"):
        step = definition.Step(name="a", kind=definition.Kind.TRAIN, needs=())
        workflow = definition.Workflow(name="flow", version="1", steps=(step,))
        return runs.Executor(
            workflow,
            store,
            {"a": lambda c: {}},
            clock=clock,
            tenure=60.0,
            owner=owner,
        )

    @staticmethod
    def lock(store):
        return json.loads(store.get(LOCK)[0])

    def test_relinquish_keeps_the_fence_so_the_next_holder_rises(
        self, store, clock
    ):
        first = self.build(store, clock, "a")
        second = self.build(store, clock, "b")
        first.acquire("r1")
        first.write(RECORD, {"state": "one"})
        first.relinquish("r1")
        assert self.lock(store)["fence"] == 1
        assert self.lock(store)["expires"] <= clock()
        second.acquire("r1")
        assert second.fences["r1"] == 2
        second.write(RECORD, {"state": "two"})
        second.relinquish("r1")
        first.acquire("r1")
        assert first.fences["r1"] == 3
        # The valid later holder is not refused by its own earlier record.
        first.write(RECORD, {"state": "three"})
        assert json.loads(store.get(RECORD)[0]) == {
            "fence": 3,
            "state": "three",
        }

    def test_a_released_lease_is_free_and_not_scanned(self, store, clock):
        executor = self.build(store, clock)
        executor.acquire("r1")
        executor.relinquish("r1")
        assert executor.fences == {}
        assert executor.scan() == []
        with pytest.raises(failures.EvictionError):
            executor.hold("r1")

    def test_holders_with_one_owner_name_are_told_apart_by_token(
        self, store, clock
    ):
        first = self.build(store, clock)
        second = self.build(store, clock)
        first.acquire("r1")
        ours = self.lock(store)["token"]
        clock.now += 61.0
        second.acquire("r1")
        assert self.lock(store)["token"] != ours
        with pytest.raises(failures.EvictionError):
            first.hold("r1")
        with pytest.raises(failures.EvictionError):
            first.write(RECORD, {"state": "late"})
        # The stale holder's release leaves the new holder's lease alone.
        first.relinquish("r1")
        assert self.lock(store)["fence"] == 2
        assert self.lock(store)["expires"] > clock()
        second.hold("r1")
        second.write(RECORD, {"state": "mine"})

    def test_a_lease_with_our_name_and_fence_but_another_token_is_not_ours(
        self, store, clock
    ):
        executor = self.build(store, clock)
        executor.acquire("r1")
        forged = {**self.lock(store), "token": "someone-else"}
        store.put(LOCK, json.dumps(forged).encode())
        with pytest.raises(failures.EvictionError, match="token"):
            executor.hold("r1")

    def test_acquiring_a_run_we_hold_again_refuses_and_keeps_our_lease(
        self, store, clock
    ):
        executor = self.build(store, clock)
        executor.acquire("r1")
        with pytest.raises(failures.BusyError, match="held by executor"):
            executor.acquire("r1")
        executor.hold("r1")
        executor.write(RECORD, {"state": "still ours"})

    def test_a_lost_race_leaves_no_token_behind(self, store, clock):
        first = self.build(store, clock, "a")
        second = self.build(store, clock, "b")
        first.acquire("r1")
        with pytest.raises(failures.BusyError):
            second.acquire("r1")
        assert second.tokens() == {}
        assert second.fences == {}
