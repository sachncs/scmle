"""A damaged checkpoint stops the run; a stale lock needs `release`.

Also: two processors cannot hold the lock together, within one process or
across processes.
"""

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

import failpoints
import pytest

from scmle.data.store import processing
from scmle.storage import objectstore

CHILD = pathlib.Path(__file__).with_name("failpoint_child.py")
ROOT = pathlib.Path(__file__).resolve().parents[2]


KINDS = (
    "empty",
    "one_byte",
    "half",
    "all_but_the_last_byte",
    "garbage",
    "bad_digest",
    "edited_processed",
    "edited_seen",
    "other_format",
    "missing_seen",
    "processed_not_a_mapping",
    "not_an_object",
)


class TestResilienceCorruption:
    """The resilience corruption tests."""

    @staticmethod
    def environment():
        found = dict(os.environ)
        found["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT), found.get("PYTHONPATH", "")]
        )
        found["OMP_NUM_THREADS"] = "1"
        return found

    @staticmethod
    def redigested(document):
        """JSON bytes for a checkpoint body with a correct digest."""
        body = {k: v for k, v in document.items() if k != "digest"}
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest()
        return json.dumps({**body, "digest": digest}, sort_keys=True).encode()

    @staticmethod
    def damage(kind, good):
        document = json.loads(good)
        if kind == "empty":
            return b""
        if kind == "one_byte":
            return good[:1]
        if kind == "half":
            return good[: len(good) // 2]
        if kind == "all_but_the_last_byte":
            return good[:-1]
        if kind == "garbage":
            return b"\x00\xff\xfe not json"
        if kind == "bad_digest":
            flipped = "0" if document["digest"][0] != "0" else "1"
            document["digest"] = flipped + document["digest"][1:]
            return json.dumps(document, sort_keys=True).encode()
        if kind == "edited_processed":
            return good.replace(b"input/o0.csv", b"input/z9.csv")
        if kind == "edited_seen":
            document["seen"] = document["seen"][:-1]
            return json.dumps(document, sort_keys=True).encode()
        if kind == "other_format":
            document["format"] = 2
            return TestResilienceCorruption.redigested(document)
        if kind == "missing_seen":
            del document["seen"]
            return TestResilienceCorruption.redigested(document)
        if kind == "processed_not_a_mapping":
            document["processed"] = 5
            return TestResilienceCorruption.redigested(document)
        if kind == "not_an_object":
            return b"[1, 2]"
        raise AssertionError(kind)

    @pytest.fixture
    def finished(self, tmp_path):
        """A store whose run finished: every input processed and checkpointed."""
        store = objectstore.Disk(tmp_path / "root")
        failpoints.Failpoints.seed(store)
        failpoints.Failpoints.processor(store).run()
        return store

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_damaged_checkpoint_stops_the_run_and_is_not_reset(
        self, finished, kind
    ):
        store = finished
        good = store.get(failpoints.STATE_KEY)[0]
        before = failpoints.Failpoints.files_of(store)
        store.put(failpoints.STATE_KEY, self.damage(kind, good))
        damaged = store.get(failpoints.STATE_KEY)[0]
        store.put("input/o9.csv", failpoints.Failpoints.object_bytes(9))
        for attempt in range(2):
            with pytest.raises(processing.CorruptError):
                failpoints.Failpoints.processor(store).run()
            assert store.get(failpoints.STATE_KEY)[0] == damaged, attempt
            assert failpoints.Failpoints.files_of(store) == before, attempt
            assert not store.exists(failpoints.LOCK_KEY), attempt
        store.put(failpoints.STATE_KEY, good)
        resumed = failpoints.Failpoints.processor(store).run()
        assert resumed.processed == ("input/o9.csv",)
        assert resumed.skipped == tuple(failpoints.Failpoints.input_keys())

    def test_a_damaged_checkpoint_stops_a_bounded_run_too(self, finished):
        store = finished
        store.put(failpoints.STATE_KEY, b"{")
        with pytest.raises(processing.CorruptError):
            failpoints.Failpoints.processor(store).run(limit=1)
        assert store.get(failpoints.STATE_KEY)[0] == b"{"

    def test_a_checkpoint_that_never_existed_starts_from_nothing(
        self, tmp_path
    ):
        store = objectstore.Disk(tmp_path / "root")
        failpoints.Failpoints.seed(store)
        result = failpoints.Failpoints.processor(store).run()
        assert result.skipped == () and len(result.processed) == 4

    def test_a_deleted_checkpoint_rewrites_the_same_outputs(self, finished):
        store = finished
        before = failpoints.Failpoints.files_of(store)
        checkpoint = store.get(failpoints.STATE_KEY)[0]
        store.delete(failpoints.STATE_KEY)
        result = failpoints.Failpoints.processor(store).run()
        assert result.processed == tuple(
            k
            for k in failpoints.Failpoints.input_keys()
            if k != failpoints.Failpoints.copy_key()
        )
        assert failpoints.Failpoints.files_of(store) == before
        assert store.get(failpoints.STATE_KEY)[0] == checkpoint

    def test_a_stale_lock_from_a_dead_process_is_released_only_by_release(
        self,
        tmp_path,
    ):
        root = tmp_path / "root"
        store = objectstore.Disk(root)
        failpoints.Failpoints.seed(store)
        child = subprocess.run(
            [
                sys.executable,
                str(CHILD),
                "kill",
                str(root),
                "lock_acquire",
                "after",
                "0",
                "plain",
            ],
            env=self.environment(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]
        assert store.exists(failpoints.LOCK_KEY)
        for attempt in range(3):
            with pytest.raises(processing.LockError):
                failpoints.Failpoints.processor(store).run()
            assert store.exists(failpoints.LOCK_KEY), attempt
            assert failpoints.Failpoints.files_of(store) == {}, attempt
        # Waiting does not release it, and neither does a run that bounds itself.
        time.sleep(0.2)
        with pytest.raises(processing.LockError):
            failpoints.Failpoints.processor(store).run(limit=1)
        failpoints.Failpoints.processor(store).release()
        assert not store.exists(failpoints.LOCK_KEY)
        result = failpoints.Failpoints.processor(store).run()
        assert result.failed is None and len(result.processed) == 4
        assert not store.exists(failpoints.LOCK_KEY)

    def test_breaking_a_lock_that_is_not_there_is_harmless(self, tmp_path):
        store = objectstore.Disk(tmp_path / "root")
        failpoints.Failpoints.processor(store).release()
        failpoints.Failpoints.seed(store)
        assert failpoints.Failpoints.processor(store).run().failed is None

    def test_a_refused_run_leaves_the_holders_lock_alone(self, tmp_path):
        store = objectstore.Disk(tmp_path / "root")
        failpoints.Failpoints.seed(store)
        store.put(failpoints.LOCK_KEY, b"someone else")
        with pytest.raises(processing.LockError):
            failpoints.Failpoints.processor(store).run()
        assert store.get(failpoints.LOCK_KEY)[0] == b"someone else"

    @staticmethod
    def race_for_lock(store, racers):
        """Every racer tries a conditional put of the lock at the same moment."""
        barrier = threading.Barrier(racers)
        winners = []
        losers = []

        def race(number):
            barrier.wait()
            try:
                store.put(
                    failpoints.LOCK_KEY, str(number).encode(), exclusive=True
                )
            except objectstore.ExistsError:
                losers.append(number)
            else:
                winners.append(number)

        threads = [
            threading.Thread(target=race, args=(n,)) for n in range(racers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return winners, losers

    def test_only_one_of_many_racing_writers_takes_the_lock(self, tmp_path):
        store = objectstore.Disk(tmp_path / "root")
        racers = 8
        for round_number in range(15):
            winners, losers = self.race_for_lock(store, racers)
            assert len(winners) == 1, round_number
            assert len(losers) == racers - 1
            assert store.get(failpoints.LOCK_KEY)[0] == str(winners[0]).encode()
            store.delete(failpoints.LOCK_KEY)

    def test_racing_processors_never_work_at_the_same_time(self, tmp_path):
        root = tmp_path / "root"
        store = objectstore.Disk(root)
        failpoints.Failpoints.seed(store)
        racers = 6
        barrier = threading.Barrier(racers)
        guard = threading.Lock()
        inside = {"now": 0, "most": 0}
        outcomes = []

        def slow_upper(frame):
            with guard:
                inside["now"] += 1
                inside["most"] = max(inside["most"], inside["now"])
            time.sleep(0.05)
            with guard:
                inside["now"] -= 1
            return failpoints.Failpoints.upper(frame)

        def race():
            run = processing.Processor(
                objectstore.Disk(root),
                failpoints.CONTRACT,
                slow_upper,
            )
            barrier.wait()
            try:
                outcomes.append(run.run())
            except processing.LockError as error:
                outcomes.append(error)

        threads = [threading.Thread(target=race) for number in range(racers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(outcomes) == racers
        assert inside["most"] == 1
        done = [o for o in outcomes if isinstance(o, processing.Processing)]
        assert done and sum(len(o.processed) for o in done) == 4
        assert sum(len(o.duplicates) for o in done) == 1
        reference = failpoints.Failpoints.reference_run(tmp_path / "root2")
        assert failpoints.Failpoints.files_of(store, ("output/",)) == {
            k: v for k, v in reference.files.items() if k.startswith("output/")
        }
        assert store.get(failpoints.STATE_KEY)[0] == reference.checkpoint
        assert not store.exists(failpoints.LOCK_KEY)

    def test_a_second_process_is_refused_while_the_first_holds_the_lock(
        self, tmp_path
    ):
        root = tmp_path / "root"
        store = objectstore.Disk(root)
        failpoints.Failpoints.seed(store)
        marker = tmp_path / "marker"
        release = tmp_path / "release"
        holder = subprocess.Popen(
            [
                sys.executable,
                str(CHILD),
                "hold",
                str(root),
                str(marker),
                str(release),
            ],
            env=self.environment(),
        )
        try:
            deadline = time.monotonic() + 100
            while not marker.exists():
                assert holder.poll() is None, "holder ended early"
                assert time.monotonic() < deadline, "holder never took the lock"
                time.sleep(0.02)
            assert store.exists(failpoints.LOCK_KEY)
            with pytest.raises(processing.LockError):
                failpoints.Failpoints.processor(store).run()
            assert store.exists(failpoints.LOCK_KEY)
            release.write_text("go")
            assert holder.wait(timeout=100) == 0
        finally:
            if holder.poll() is None:
                holder.kill()
        assert not store.exists(failpoints.LOCK_KEY)
        done = failpoints.Failpoints.processor(store).run()
        assert done.processed == () and done.skipped == tuple(
            failpoints.Failpoints.input_keys()
        )
        reference = failpoints.Failpoints.reference_run(tmp_path / "root2")
        assert failpoints.Failpoints.files_of(store, ("output/",)) == {
            k: v for k, v in reference.files.items() if k.startswith("output/")
        }
