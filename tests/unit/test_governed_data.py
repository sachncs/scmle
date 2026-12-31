"""Snapshots, quality gates and incremental processing on the local backend."""

import datetime
import json

import pandas
import pytest

from scmle.contracts import errors
from scmle.data.store import processing
from scmle.data.store import quality
from scmle.data.store import snapshot
from scmle.runtime import retry
from scmle.storage import objectstore

CONTRACT = snapshot.Contract(
    name="orders",
    schema_version="2",
    columns={"id": "int", "amount": "float", "region": "string"},
    max_age_seconds=7200,
    keys=("id",),
)
CSV = "id,amount,region\n1,10.5,north\n2,20.0,south\n3,5.25,north\n"


class GovernedData:
    """Fixtures and helpers the governed data tests share."""

    @staticmethod
    def pick(store, key="o.csv", hours=0.0):
        """A reader whose clock is `hours` after the object was modified."""
        modified = snapshot.Reader.parse(store.head(key).modified)
        now = modified + datetime.timedelta(hours=hours)
        return snapshot.Reader(store, clock=lambda: now)

    # ---- quality gates -------------------------------------------------------

    @staticmethod
    def prepared(store, text=CSV, hours=0.0):
        store.put("o.csv", text.encode())
        return GovernedData.pick(store, hours=hours).read("o.csv", CONTRACT)

    # ---- incremental processing ------------------------------------------------

    @staticmethod
    def upper(frame):
        return frame.assign(region=frame["region"].str.upper())

    @staticmethod
    def seed(store):
        store.put("input/a.csv", CSV.encode())
        store.put(
            "input/b.csv",
            b"id,amount,region\n3,5.25,north\n4,8.0,south\n4,8.0,south\n5,1.0,north\n",
        )


class TestGovernedData:
    """The governed data tests."""

    @pytest.fixture
    def store(self, tmp_path):
        return objectstore.Disk(tmp_path / "root")

    def test_every_read_records_identity_schema_freshness_and_lineage(
        self, store
    ):
        store.put("in/orders.csv", CSV.encode())
        frame, record = GovernedData.pick(store, "in/orders.csv").read(
            "in/orders.csv", CONTRACT
        )
        assert len(frame) == 3
        assert record.uri == store.uri("in/orders.csv")
        assert record.sha256 == objectstore.Depot.checksum(CSV.encode())
        assert record.size == len(CSV) and record.rows == 3
        assert record.schema_version == "2" and record.conforms
        assert record.schema_digest == CONTRACT.digest
        assert record.freshness == snapshot.FRESH
        assert record.identifier.startswith("snap-")
        ignored, child = GovernedData.pick(store, "in/orders.csv").read(
            "in/orders.csv", CONTRACT, parents=[record]
        )
        assert child.lineage == (record.identifier,)

    def test_snapshot_ids_follow_the_content(self, store):
        store.put("o.csv", CSV.encode())
        reader = GovernedData.pick(store)
        ignored, first = reader.read("o.csv", CONTRACT)
        ignored, again = reader.read("o.csv", CONTRACT)
        store.put("o.csv", (CSV + "4,1.0,south\n").encode())
        ignored, changed = reader.read("o.csv", CONTRACT)
        assert first.identifier == again.identifier
        assert changed.identifier != first.identifier
        assert len(reader.log.records) == 3

    def test_staleness_and_schema_drift_are_recorded_not_hidden(self, store):
        store.put("o.csv", CSV.encode())
        ignored, stale = GovernedData.pick(store, hours=5).read(
            "o.csv", CONTRACT
        )
        assert stale.freshness == snapshot.STALE and stale.age > 7200
        store.put("d.csv", b"id,amount\n1,2.0\n")
        ignored, drifted = GovernedData.pick(store, "d.csv").read(
            "d.csv", CONTRACT
        )
        assert not drifted.conforms
        assert drifted.schema_digest != CONTRACT.digest
        open_ended = snapshot.Contract(
            name="x", schema_version="1", columns={"id": "int"}
        )
        ignored, free = GovernedData.pick(store, "d.csv").read(
            "d.csv", open_ended
        )
        assert free.freshness == snapshot.UNKNOWN

    def test_the_read_log_persists_and_traces_lineage(self, store, tmp_path):
        log = snapshot.Log(tmp_path / "reads.jsonl")
        store.put("raw.csv", CSV.encode())
        store.put("clean.csv", CSV.encode() + b"9,1.0,south\n")
        reader = snapshot.Reader(store, log)
        ignored, raw = reader.read("raw.csv", CONTRACT)
        ignored, clean = reader.read("clean.csv", CONTRACT, parents=[raw])
        lines = (tmp_path / "reads.jsonl").read_text().splitlines()
        assert [json.loads(line)["identifier"] for line in lines] == [
            raw.identifier,
            clean.identifier,
        ]
        trace = log.trace(clean.identifier)
        assert [r.identifier for r in trace] == [
            clean.identifier,
            raw.identifier,
        ]
        with pytest.raises(snapshot.SnapshotError):
            log.trace("snap-unknown")

    def test_unreadable_objects_fail_clearly(self, store):
        store.put("x.bin", b"\x00\x01")
        with pytest.raises(snapshot.SnapshotError):
            GovernedData.pick(store, "x.bin").read("x.bin", CONTRACT)
        with pytest.raises(objectstore.AbsentError):
            snapshot.Reader(store).read("missing.csv", CONTRACT)

    def test_a_contract_is_validated(self):
        for bad in (
            {"name": "", "schema_version": "1", "columns": {"a": "int"}},
            {"name": "n", "schema_version": "1", "columns": {"a": "decimal"}},
            {
                "name": "n",
                "schema_version": "1",
                "columns": {"a": "int"},
                "keys": ("b",),
            },
            {
                "name": "n",
                "schema_version": "1",
                "columns": {"a": "int"},
                "max_age_seconds": 0,
            },
        ):
            with pytest.raises(errors.ConfigError):
                snapshot.Contract(**bad)

    @staticmethod
    def gate_for(store, *rules):
        return quality.Gate(rules, store)

    def test_a_clean_dataset_passes_both_stages(self, store):
        frame, record = GovernedData.prepared(store)
        gate = self.gate_for(
            store,
            quality.Schema(),
            quality.Freshness(),
            quality.Rows(3),
            quality.Keys(),
        )
        for stage in quality.Stage:
            result = gate.run(frame, record, CONTRACT, stage)
            assert result.report.decision == "passed" and len(result.frame) == 3
        assert store.exists(f"quality/{record.identifier}-train.json")

    def test_fail_policy_stops_the_run_with_the_report(self, store):
        frame, record = GovernedData.prepared(store, hours=9)
        gate = self.gate_for(
            store, quality.Freshness(policy=quality.Severity.FAIL)
        )
        with pytest.raises(quality.GateError) as raised:
            gate.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        assert not raised.value.quarantined
        assert raised.value.report.decision == "failed"
        assert "freshness" in str(raised.value)

    def test_row_level_quarantine_removes_and_keeps_the_rows(self, store):
        frame, record = GovernedData.prepared(
            store, CSV + "2,20.0,south\n4,-5.0,north\n5,5000.0,north\n"
        )
        gate = self.gate_for(
            store,
            quality.Keys(policy=quality.Severity.QUARANTINE),
            quality.Range(
                "amount", 0, 1000, policy=quality.Severity.QUARANTINE
            ),
        )
        result = gate.run(frame, record, CONTRACT, quality.Stage.INFERENCE)
        assert list(result.frame["id"]) == [1, 2, 3]
        assert list(result.quarantined["id"]) == [2, 4, 5]
        assert result.report.decision == "rows_quarantined"
        assert result.report.rows_in == 6 and result.report.rows_out == 3
        held = store.get(f"quarantine/{record.identifier}/rows-inference.csv")[
            0
        ]
        assert held.decode().count("\n") == 4

    def test_dataset_level_quarantine_holds_the_snapshot_until_released(
        self, store
    ):
        frame, record = GovernedData.prepared(
            store, "id,amount,region\n1,1.0,north\n"
        )
        gate = self.gate_for(
            store, quality.Rows(5, policy=quality.Severity.QUARANTINE)
        )
        with pytest.raises(quality.GateError) as raised:
            gate.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        assert raised.value.quarantined
        permissive = self.gate_for(store, quality.Rows(1))
        with pytest.raises(quality.GateError, match="is quarantined"):
            permissive.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        permissive.release(record.identifier)
        assert permissive.run(frame, record, CONTRACT, quality.Stage.TRAIN)

    def test_warn_policy_records_and_continues(self, store):
        frame, record = GovernedData.prepared(
            store, "id,amount,region\n1,,north\n2,2.0,south\n"
        )
        gate = self.gate_for(
            store,
            quality.Nulls("amount", 0.1, policy=quality.Severity.WARN),
            quality.Complete("amount", policy=quality.Severity.WARN),
        )
        result = gate.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        assert result.report.decision == "passed_with_warnings"
        assert len(result.frame) == 2
        failed = [f.rule for f in result.report.findings if not f.passed]
        assert failed == ["null_fraction", "no_nulls"]

    def test_rules_apply_only_to_their_stages(self, store):
        frame, record = GovernedData.prepared(
            store, "id,amount,region\n1,1.0,north\n"
        )
        only_train = quality.Rows(10, stages=[quality.Stage.TRAIN])
        gate = self.gate_for(store, only_train)
        with pytest.raises(quality.GateError):
            gate.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        result = gate.run(frame, record, CONTRACT, quality.Stage.INFERENCE)
        assert result.report.findings == ()

    def test_schema_drift_and_allowed_values_are_caught(self, store):
        store.put("d.csv", b"id,amount\n1,2.0\n")
        frame, record = GovernedData.pick(store, "d.csv").read(
            "d.csv", CONTRACT
        )
        with pytest.raises(quality.GateError, match="missing column region"):
            self.gate_for(store, quality.Schema()).run(
                frame, record, CONTRACT, quality.Stage.INFERENCE
            )
        frame, record = GovernedData.prepared(store, CSV + "6,1.0,mars\n")
        gate = self.gate_for(
            store,
            quality.Membership(
                "region", ["north", "south"], policy=quality.Severity.QUARANTINE
            ),
        )
        result = gate.run(frame, record, CONTRACT, quality.Stage.TRAIN)
        assert list(result.quarantined["region"]) == ["mars"]

    def test_a_gate_needs_rules_and_valid_policies(self):
        with pytest.raises(errors.ConfigError):
            quality.Gate([])
        with pytest.raises(ValueError):
            quality.Rows(1, policy="explode")

    @staticmethod
    def processor(store, **options):
        options.setdefault("sleep", lambda seconds: None)
        return processing.Processor(
            store, CONTRACT, GovernedData.upper, **options
        )

    @staticmethod
    def outputs(store):
        return {m.key: store.get(m.key)[0] for m in store.catalog("output/")}

    def test_incremental_runs_process_each_object_once_and_deduplicate(
        self, store
    ):
        # Enforces docs/GOVERNED_DATA.md:63.
        # Enforces website/src/pages/docs/governed-data.astro:36.
        GovernedData.seed(store)
        first = self.processor(store).run()
        assert first.processed == ("input/a.csv", "input/b.csv")
        assert first.duplicate_rows == 2 and first.rows_out == 5
        assert first.failed is None
        rows = self.outputs(store)["output/b.csv"].decode().strip().splitlines()
        assert rows == ["id,amount,region", "4,8.0,SOUTH", "5,1.0,NORTH"]
        second = self.processor(store).run()
        assert second.processed == () and second.skipped == first.processed
        store.put(
            "input/c.csv", b"id,amount,region\n6,2.0,south\n1,10.5,north\n"
        )
        third = self.processor(store).run()
        assert third.processed == ("input/c.csv",)
        assert third.duplicate_rows == 1 and third.rows_out == 1

    def test_a_repeated_upload_is_skipped_and_a_changed_input_is_refused(
        self, store
    ):
        # Enforces docs/GOVERNED_DATA.md:63.
        GovernedData.seed(store)
        self.processor(store).run()
        store.put("input/a-copy.csv", CSV.encode())
        result = self.processor(store).run()
        assert result.duplicates == ("input/a-copy.csv",)
        assert result.processed == ()
        store.put("input/a.csv", (CSV + "7,1.0,south\n").encode())
        with pytest.raises(processing.ChangedError):
            self.processor(store).run()

    def test_the_result_is_deterministic(self, tmp_path):
        first = objectstore.Disk(tmp_path / "one")
        second = objectstore.Disk(tmp_path / "two")
        for target in (first, second):
            GovernedData.seed(target)
            self.processor(target).run()
        assert self.outputs(first) == self.outputs(second)

    def test_a_crash_between_output_and_checkpoint_recovers_without_duplicates(
        self,
        store,
        tmp_path,
    ):
        # Enforces docs/GOVERNED_DATA.md:63.
        # Enforces website/src/pages/docs/governed-data.astro:36.
        GovernedData.seed(store)

        class Crash(BaseException):
            pass

        def crash_on_b(key):
            if key == "input/b.csv":
                raise Crash

        crashing = self.processor(store, hook=crash_on_b)
        with pytest.raises(Crash):
            crashing.run()
        # A killed process cannot release its lock.
        store.put("state/lock", b"locked")
        assert "output/b.csv" in self.outputs(store)
        state = processing.Checkpoint.decode(
            store.get("state/checkpoint.json")[0]
        )
        assert list(state.processed) == ["input/a.csv"]
        with pytest.raises(processing.LockError):
            self.processor(store).run()
        self.processor(store).release()
        resumed = self.processor(store).run()
        assert resumed.processed == ("input/b.csv",)
        final = processing.Checkpoint.decode(
            store.get("state/checkpoint.json")[0]
        )
        assert set(final.processed) == {"input/a.csv", "input/b.csv"}
        reference = objectstore.Disk(tmp_path / "reference")
        GovernedData.seed(reference)
        self.processor(reference).run()
        assert self.outputs(store) == self.outputs(reference)

    def test_transient_failures_are_retried_with_backoff(self, store):
        # Enforces docs/GOVERNED_DATA.md:63.
        # Enforces website/src/pages/docs/governed-data.astro:36.
        GovernedData.seed(store)
        calls = {"n": 0}

        def flaky(frame):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise retry.TransientError("warehouse busy")
            return GovernedData.upper(frame)

        waits = []
        run = processing.Processor(
            store,
            CONTRACT,
            flaky,
            policy=retry.Retries(
                attempts=4, base_delay_seconds=1.0, factor=2.0
            ),
            sleep=waits.append,
        ).run()
        assert run.failed is None and run.processed == (
            "input/a.csv",
            "input/b.csv",
        )
        assert waits == [1.0, 2.0] and run.retries == (1.0, 2.0)

    def test_exhausted_or_permanent_failures_stop_at_the_object_and_keep_progress(
        self,
        store,
        tmp_path,
    ):
        GovernedData.seed(store)

        def broken_on_b(frame):
            if 4 in frame["id"].tolist():
                raise errors.DataError("bad batch")
            return GovernedData.upper(frame)

        run = processing.Processor(
            store, CONTRACT, broken_on_b, sleep=lambda s: None
        ).run()
        assert run.processed == ("input/a.csv",)
        assert run.failed == "input/b.csv" and "bad batch" in run.error
        assert not store.exists("output/b.csv")
        assert not store.exists("state/lock")
        fixed = self.processor(store).run()
        assert fixed.processed == ("input/b.csv",)

        def always_busy(frame):
            raise retry.TransientError("down")

        other = objectstore.Disk(tmp_path / "reference")
        GovernedData.seed(other)
        run = processing.Processor(
            other,
            CONTRACT,
            always_busy,
            policy=retry.Retries(attempts=2, base_delay_seconds=0.0),
            sleep=lambda s: None,
        ).run()
        assert run.failed == "input/a.csv" and "RetryError" in run.error

    def test_an_input_error_propagates_as_the_value_error_it_was(self, store):
        # ERR-20: the bare ValueError became InputError; it is not swallowed.
        GovernedData.seed(store)

        def rejects_b(frame):
            if 4 in frame["id"].tolist():
                raise errors.InputError("bad value")
            return GovernedData.upper(frame)

        with pytest.raises(ValueError, match="bad value"):
            processing.Processor(
                store, CONTRACT, rejects_b, sleep=lambda s: None
            ).run()
        assert not store.exists("state/lock")
        assert self.processor(store).run().processed == ("input/b.csv",)

    def test_the_gate_runs_before_processing_and_quarantine_is_respected(
        self, store, tmp_path
    ):
        store.put("input/a.csv", (CSV + "9,-1.0,north\n").encode())
        gate = quality.Gate(
            [
                quality.Range(
                    "amount", 0, 100, policy=quality.Severity.QUARANTINE
                )
            ],
            store,
        )
        run = self.processor(store, gate=gate).run()
        assert run.rows_out == 3
        strict = quality.Gate([quality.Range("amount", 0, 1)], store)
        other = objectstore.Disk(tmp_path / "reference")
        other.put("input/a.csv", CSV.encode())
        failed = processing.Processor(
            other,
            CONTRACT,
            GovernedData.upper,
            gate=quality.Gate([quality.Range("amount", 0, 1)], other),
            sleep=lambda s: None,
        ).run()
        assert failed.failed == "input/a.csv" and "GateError" in failed.error
        assert strict

    def test_a_damaged_checkpoint_is_never_silently_reset(self, store):
        # Enforces docs/GOVERNED_DATA.md:63.
        GovernedData.seed(store)
        self.processor(store).run()
        data = store.get("state/checkpoint.json")[0]
        store.put(
            "state/checkpoint.json",
            data.replace(b"input/a.csv", b"input/z.csv"),
        )
        with pytest.raises(processing.CorruptError):
            self.processor(store).run()
        store.put("state/checkpoint.json", b"not json")
        with pytest.raises(processing.CorruptError):
            self.processor(store).run()
        assert not store.exists("state/lock")

    @pytest.mark.parametrize("stored", [b"1", b"[]", b'"text"', b"null"])
    def test_a_checkpoint_that_is_not_an_object_is_reported_as_corrupt(
        self, stored
    ):
        with pytest.raises(processing.CorruptError):
            processing.Checkpoint.decode(stored)

    def test_a_second_run_cannot_share_the_checkpoint(self, store):
        # Enforces docs/GOVERNED_DATA.md:63.
        # Enforces website/src/pages/docs/governed-data.astro:36.
        GovernedData.seed(store)
        store.put("state/lock", b"someone")
        with pytest.raises(processing.LockError):
            self.processor(store).run()
        assert store.exists("state/lock")

    def test_a_limit_bounds_a_run_and_the_next_continues(self, store):
        GovernedData.seed(store)
        first = self.processor(store).run(limit=1)
        assert first.processed == ("input/a.csv",)
        second = self.processor(store).run()
        assert second.processed == ("input/b.csv",) and second.skipped == (
            "input/a.csv",
        )

    def test_processing_needs_key_columns(self):
        contract = snapshot.Contract(
            name="x", schema_version="1", columns={"id": "int"}
        )
        with pytest.raises(errors.ConfigError):
            processing.Processor(
                objectstore.Disk("/tmp/unused"), contract, GovernedData.upper
            )

    def test_the_frame_dtype_kinds_are_reader_independent(self):
        frame = pandas.DataFrame(
            {"a": [1], "b": [1.5], "c": ["x"], "d": [True]}
        )
        assert snapshot.Contract.dtypes(frame) == {
            "a": "int",
            "b": "float",
            "c": "string",
            "d": "bool",
        }

    def test_a_connector_reader_reads_the_object_a_store_uri_names(self, store):
        store.put("data/a.csv", b"x,y\n1,2\n")
        read = snapshot.Fetcher(store)

        assert read(store.uri("data/a.csv")) == b"x,y\n1,2\n"
        with pytest.raises(objectstore.AbsentError):
            read(store.uri("data/missing.csv"))
