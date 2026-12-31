"""Targeted tests for incremental-reader behaviours the main suite left open."""

import datetime
import json

import pytest

from scmle.data.readers import connectors
from scmle.data.readers import incremental

URI = "kafka://broker/topic"


class TestIncrementalReadersMutants:
    """The incremental readers mutants tests."""

    @staticmethod
    def make_event(
        identifier="a", sequence=1, occurred="2026-01-01T00:00:00Z", **kw
    ):
        return incremental.Event(
            identifier=identifier,
            sequence=sequence,
            occurred=occurred,
            payload={"v": 1},
            **kw,
        )

    @staticmethod
    def make_source(events=(), policy=incremental.Lateness.REJECT):
        return incremental.Replay(URI, events, policy)

    def test_incremental_error_keeps_code_uri_and_ordered_details(self):
        error = incremental.IncrementalError(
            "bad_code",
            "the message",
            "kafka://x/y",
            {"extra": 3, "code": "over"},
        )

        assert error.code == "bad_code"
        assert error.uri == "kafka://x/y"
        assert str(error) == "the message"
        assert error.details == {
            "code": "over",
            "source_uri": "kafka://x/y",
            "extra": 3,
        }
        assert error.category == "data"
        plain = incremental.IncrementalError("c", "m", "u")
        assert plain.details == {"code": "c", "source_uri": "u"}
        assert plain.details is not None

    def test_parse_timestamp_converts_to_utc_and_names_the_field(self):
        parsed = incremental.Event.parse("2026-01-01T05:30:00+05:30", "when")

        assert parsed == datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        assert parsed.utcoffset() == datetime.timedelta(0)
        with pytest.raises(ValueError, match=r"^when must not be empty$"):
            incremental.Event.parse("  ", "when")
        with pytest.raises(ValueError, match=r"^when must not be empty$"):
            incremental.Event.parse(5, "when")
        with pytest.raises(ValueError, match=r"^when must be ISO-8601$"):
            incremental.Event.parse("yesterday", "when")
        with pytest.raises(ValueError, match=r"^when must include a timezone$"):
            incremental.Event.parse("2026-01-01T00:00:00", "when")

    def test_event_validation_messages_and_types(self):
        with pytest.raises(ValueError, match=r"^identifier must not be empty$"):
            self.make_event(identifier="  ")
        with pytest.raises(ValueError, match=r"^identifier must not be empty$"):
            self.make_event(identifier=4)
        with pytest.raises(TypeError, match=r"^sequence must be an integer$"):
            self.make_event(sequence=True)
        with pytest.raises(TypeError, match=r"^sequence must be an integer$"):
            self.make_event(sequence=1.0)
        with pytest.raises(
            ValueError, match=r"^sequence must be a positive integer$"
        ):
            self.make_event(sequence=0)
        assert self.make_event(sequence=1).sequence == 1
        with pytest.raises(ValueError, match=r"^occurred must be ISO-8601$"):
            self.make_event(occurred="nope")
        with pytest.raises(ValueError, match=r"^ingested must be ISO-8601$"):
            self.make_event(ingested="nope")
        with pytest.raises(TypeError, match=r"^payload must be a mapping$"):
            incremental.Event(
                identifier="a",
                sequence=1,
                occurred="2026-01-01T00:00:00Z",
                payload=[1],
            )
        original = {"k": 1}
        event = incremental.Event(
            identifier="a",
            sequence=1,
            occurred="2026-01-01T00:00:00Z",
            payload=original,
        )
        assert event.payload == original
        assert event.payload is not original

    def test_event_dict_round_trip_includes_ingested_only_when_set(self):
        plain = self.make_event()
        assert plain.encode() == {
            "schema_version": 2,
            "identifier": "a",
            "sequence": 1,
            "occurred": "2026-01-01T00:00:00Z",
            "payload": {"v": 1},
        }
        stamped = self.make_event(ingested="2026-01-02T00:00:00Z")
        assert stamped.encode()["ingested"] == "2026-01-02T00:00:00Z"
        assert incremental.Event.decode(stamped.encode()) == stamped
        assert incremental.Event.decode(plain.encode()).ingested == ""
        with pytest.raises(KeyError, match="identifier"):
            incremental.Event.decode(
                {
                    "event_id": 7,
                    "sequence": "3",
                    "event_time": "2026-01-01T00:00:00Z",
                    "payload": {},
                }
            )

    def test_checkpoint_validation_and_round_trip(self):
        with pytest.raises(ValueError, match=r"^source must not be empty$"):
            incremental.Checkpoint(source="  ")
        with pytest.raises(TypeError, match=r"^sequence must be an integer$"):
            incremental.Checkpoint(source="s", sequence=True)
        with pytest.raises(TypeError, match=r"^sequence must be an integer$"):
            incremental.Checkpoint(source="s", sequence="1")
        with pytest.raises(
            ValueError, match=r"^sequence must be a non-negative integer$"
        ):
            incremental.Checkpoint(source="s", sequence=-1)
        with pytest.raises(ValueError, match=r"^watermark must be ISO-8601$"):
            incremental.Checkpoint(source="s", sequence=0, watermark="later")
        assert incremental.Checkpoint(source="s", sequence=0).sequence == 0

        point = incremental.Checkpoint(
            source="s", sequence=4, watermark="2026-01-01T00:00:00+00:00"
        )
        assert point.encode() == {
            "source": "s",
            "sequence": 4,
            "watermark": "2026-01-01T00:00:00+00:00",
        }
        assert incremental.Checkpoint.decode(point.encode()) == point
        loose = incremental.Checkpoint.decode({"source": 12, "sequence": "5"})
        assert loose == incremental.Checkpoint(
            source="12", sequence=5, watermark=""
        )
        with pytest.raises(ValueError, match=r"different source"):
            point.bind("other")
        assert point.bind("s") is point

    def test_batch_validation_messages(self):
        point = incremental.Checkpoint(source="s")
        with pytest.raises(ValueError, match=r"^batch and checkpoint source"):
            incremental.Batch(identity="other", events=(), checkpoint=point)
        with pytest.raises(
            TypeError, match=r"^events must contain Event values$"
        ):
            incremental.Batch(identity="s", events=("x",), checkpoint=point)
        with pytest.raises(
            ValueError, match=r"^duplicate_event_ids must be sorted"
        ):
            incremental.Batch(
                identity="s", events=(), checkpoint=point, duplicates=("b", "a")
            )
        with pytest.raises(ValueError, match=r"^late_event_ids must be sorted"):
            incremental.Batch(
                identity="s",
                events=(),
                checkpoint=point,
                duplicates=(),
                late=("b", "a"),
            )
        with pytest.raises(ValueError, match=r"^late_event_ids must be sorted"):
            incremental.Batch(
                identity="s",
                events=(),
                checkpoint=point,
                duplicates=(),
                late=("a", "a"),
            )
        batch = incremental.Batch(
            identity="s", events=(self.make_event("z"),), checkpoint=point
        )
        assert batch.identities == ("z",)

    def test_receipt_encode_and_validation(self):
        point = incremental.Checkpoint(source="s", sequence=2)
        receipt = incremental.Ack(
            identity="s", accepted=("a",), duplicates=("b",), checkpoint=point
        )
        assert receipt.encode() == {
            "schema_version": 3,
            "source": "s",
            "accepted": ["a"],
            "duplicates": ["b"],
            "checkpoint": point.encode(),
        }
        with pytest.raises(
            ValueError, match=r"^source_identity must not be empty$"
        ):
            incremental.Ack(
                identity=" ",
                accepted=(),
                duplicates=(),
                checkpoint=incremental.Checkpoint(source=" x"),
            )
        with pytest.raises(ValueError, match=r"^receipt and checkpoint source"):
            incremental.Ack(
                identity="t", accepted=(), duplicates=(), checkpoint=point
            )
        with pytest.raises(
            ValueError, match=r"^accepted_event_ids must be sorted and unique$"
        ):
            incremental.Ack(
                identity="s",
                accepted=("b", "a"),
                duplicates=(),
                checkpoint=point,
            )
        with pytest.raises(
            ValueError, match=r"^duplicate_event_ids must be sorted and unique$"
        ):
            incremental.Ack(
                identity="s",
                accepted=(),
                duplicates=("b", "a"),
                checkpoint=point,
            )
        with pytest.raises(
            ValueError, match=r"^accepted and duplicate event IDs"
        ):
            incremental.Ack(
                identity="s",
                accepted=("a",),
                duplicates=("a",),
                checkpoint=point,
            )

    def test_acknowledgement_validation_and_round_trip(self):
        point = incremental.Checkpoint(source="s", sequence=1)
        ack = incremental.Acknowledgement(
            source="s", consumer="g", events=("a", "b"), checkpoint=point
        )
        assert ack.encode() == {
            "schema_version": 2,
            "source": "s",
            "consumer": "g",
            "events": ["a", "b"],
            "checkpoint": point.encode(),
        }
        assert incremental.Acknowledgement.decode(ack.encode()) == ack
        for version in (3, None):
            record = ack.encode()
            record["schema_version"] = version
            with pytest.raises(
                ValueError,
                match=r"^(unsupported acknowledgement schema version$|"
                r"EventAcknowledgement record has schema version 3; this build "
                r"reads only version 2)",
            ):
                incremental.Acknowledgement.decode(record)
        with pytest.raises(ValueError, match=r"^source must not be empty$"):
            incremental.Acknowledgement(
                source=" ",
                consumer="g",
                events=(),
                checkpoint=incremental.Checkpoint(source="x"),
            )
        with pytest.raises(ValueError, match=r"^consumer must not be empty$"):
            incremental.Acknowledgement(
                source="s", consumer=" ", events=(), checkpoint=point
            )
        with pytest.raises(
            ValueError, match=r"^events must be sorted and unique$"
        ):
            incremental.Acknowledgement(
                source="s", consumer="g", events=("b", "a"), checkpoint=point
            )
        with pytest.raises(
            ValueError, match=r"^acknowledgement and checkpoint"
        ):
            incremental.Acknowledgement(
                source="s",
                consumer="g",
                events=(),
                checkpoint=incremental.Checkpoint(source="t"),
            )

    def test_consumption_validation_and_dict(self):
        point = incremental.Checkpoint(source="s", sequence=1)
        receipt = incremental.Ack(
            identity="s", accepted=("a",), duplicates=(), checkpoint=point
        )
        done = incremental.Consumption(
            identity="s", group="g", receipt=receipt, acknowledged=("a",)
        )
        assert done.encode() == {
            "schema_version": 3,
            "source": "s",
            "consumer": "g",
            "receipt": receipt.encode(),
            "acknowledged": ["a"],
        }
        with pytest.raises(ValueError, match=r"^result and receipt source"):
            incremental.Consumption(
                identity="t", group="g", receipt=receipt, acknowledged=()
            )
        with pytest.raises(
            ValueError, match=r"^consumer_group must not be empty$"
        ):
            incremental.Consumption(
                identity="s", group="  ", receipt=receipt, acknowledged=()
            )
        with pytest.raises(
            ValueError,
            match=r"^acknowledged_event_ids must be sorted and unique$",
        ):
            incremental.Consumption(
                identity="s",
                group="g",
                receipt=receipt,
                acknowledged=("b", "a"),
            )

    def test_event_source_accepts_a_policy_string_and_rejects_unknown(self):
        source = incremental.Replay(URI, (), "drop")
        assert source.policy.lateness is incremental.Lateness.DROP
        explicit = self.make_source(policy=incremental.Lateness.ACCEPT)
        assert explicit.policy.lateness is incremental.Lateness.ACCEPT
        with pytest.raises(ValueError, match=r"not a valid Lateness"):
            incremental.Replay(URI, (), "ignore")
        default = incremental.Replay(URI, ())
        assert default.policy.lateness is incremental.Lateness.REJECT
        assert default.uri == "kafka://broker/topic"

    def test_checkpoint_mismatch_reports_the_checkpoint(self):
        source = self.make_source()
        foreign = incremental.Checkpoint(source="other", sequence=3)
        with pytest.raises(incremental.IncrementalError) as caught:
            source.rebind(foreign)
        assert caught.value.code == "checkpoint_mismatch"
        assert caught.value.details["checkpoint"] == foreign.encode()
        assert caught.value.uri == source.uri
        assert str(caught.value) == "checkpoint belongs to a different source"
        fresh = source.rebind(None)
        assert fresh == incremental.Checkpoint(source=source.identity)

    def test_select_events_orders_deduplicates_and_limits(self):
        events = [
            self.make_event("c", 3, "2026-01-03T00:00:00Z"),
            self.make_event("a", 1, "2026-01-01T00:00:00Z"),
            self.make_event("b", 2, "2026-01-02T00:00:00Z"),
            self.make_event("a", 1, "2026-01-01T00:00:00Z"),
        ]
        source = self.make_source()
        batch = source.select(events, limit=2, seen=["c"])

        assert batch.identities == ("a", "b")
        assert batch.duplicates == ("a", "c")
        assert batch.more is False
        assert batch.checkpoint.sequence == 2
        assert batch.checkpoint.watermark == "2026-01-02T00:00:00+00:00"
        more = source.select(events, limit=1)
        assert more.more is True
        assert more.identities == ("a",)
        with pytest.raises(ValueError, match=r"^limit must be positive$"):
            source.select(events, limit=0)
        with pytest.raises(
            TypeError, match=r"^transport records must yield Event"
        ):
            source.select(["x"])

    def test_select_events_late_policies(self):
        point = incremental.Checkpoint(
            source=self.make_source().identity,
            sequence=5,
            watermark="2026-02-01T00:00:00+00:00",
        )
        old = self.make_event("old", 3, "2026-01-01T00:00:00Z")
        new = self.make_event("new", 6, "2026-03-01T00:00:00Z")

        with pytest.raises(incremental.IncrementalError) as caught:
            self.make_source().select([old, new], point)
        assert caught.value.code == "late_event"
        assert str(caught.value) == "event 'old' is older than checkpoint"
        assert caught.value.details["event_id"] == "old"
        assert caught.value.details["event_sequence"] == 3
        assert caught.value.details["checkpoint_sequence"] == 5

        dropped = self.make_source(policy=incremental.Lateness.DROP).select(
            [old, new], point
        )
        assert dropped.identities == ("new",)
        assert dropped.late == ("old",)

        kept = self.make_source(policy=incremental.Lateness.ACCEPT).select(
            [old, new], point
        )
        assert kept.identities == ("old", "new")
        assert kept.late == ("old",)
        assert kept.checkpoint.sequence == 6

    def test_select_events_keeps_the_checkpoint_when_nothing_is_selected(self):
        point = incremental.Checkpoint(
            source=self.make_source().identity,
            sequence=5,
            watermark="2026-02-01T00:00:00Z",
        )
        batch = self.make_source().select([], point)
        assert batch.events == ()
        assert batch.checkpoint.sequence == 5
        assert batch.checkpoint.watermark == "2026-02-01T00:00:00+00:00"
        empty = self.make_source().select([])
        assert empty.checkpoint.sequence == 0
        assert empty.checkpoint.watermark == ""
        earlier = self.make_source(policy=incremental.Lateness.ACCEPT).select(
            [self.make_event("e", 2, "2026-01-01T00:00:00Z")], point
        )
        assert earlier.checkpoint.sequence == 5
        assert earlier.checkpoint.watermark == "2026-02-01T00:00:00+00:00"

    def test_read_events_uses_the_available_events(self):
        source = self.make_source([self.make_event("a", 1)])
        batch = source.read()
        assert batch.identities == ("a",)
        calls = self.make_source(lambda: [self.make_event("b", 2)])
        assert calls.read().identities == ("b",)

    def test_stream_source_validation_and_polling(self):
        seen = []

        def reader(uri, checkpoint, limit):
            seen.append((uri, checkpoint, limit))
            return [self.make_event("a", 1), self.make_event("b", 2)]

        with pytest.raises(connectors.SchemeError):
            incremental.Stream("http://x/y", reader)
        with pytest.raises(TypeError, match=r"^event_reader must be callable$"):
            incremental.Stream(URI, "nope")
        stream = incremental.Stream("  KAFKA://broker/topic ", reader)
        assert stream.uri == "kafka://broker/topic"
        assert isinstance(stream.budget, connectors.Retries)
        budget = connectors.Retries()
        assert incremental.Stream(URI, reader, budget=budget).budget is budget

        with pytest.raises(incremental.IncrementalError) as caught:
            stream.unconsumed()
        assert caught.value.code == "bounded_poll_required"
        assert caught.value.uri == stream.uri

        with pytest.raises(ValueError, match=r"^limit must be positive$"):
            stream.poll(incremental.Checkpoint(source="s"), 0)
        with pytest.raises(incremental.IncrementalError) as exceeded:
            stream.poll(incremental.Checkpoint(source="s"), 1)
        assert exceeded.value.code == "batch_limit_exceeded"
        assert exceeded.value.details["limit"] == 1
        assert exceeded.value.details["received"] == 2

        batch = stream.read(limit=5)
        assert batch.identities == ("a", "b")
        assert seen[-1][0] == "kafka://broker/topic"
        assert seen[-1][2] == 5
        assert seen[-1][1] == incremental.Checkpoint(source=stream.identity)

    def test_committed_state_round_trip_and_validation(self):
        point = incremental.Checkpoint(source="s", sequence=2)
        state = incremental.Settlement(checkpoint=point, seen=("a", "b"))
        assert state.encode() == {
            "schema_version": 2,
            "checkpoint": point.encode(),
            "seen": ["a", "b"],
        }
        assert incremental.Settlement.decode(state.encode()) == state
        for version in (3, None):
            record = state.encode()
            record["schema_version"] = version
            with pytest.raises(
                ValueError,
                match=r"^(unsupported incremental state schema version$|"
                r"Settlement record has schema version 3; this build reads only "
                r"version 2)",
            ):
                incremental.Settlement.decode(record)
        with pytest.raises(ValueError, match=r"^seen must be sorted"):
            incremental.Settlement(checkpoint=point, seen=("b", "a"))

    @staticmethod
    def make_ledger(tmp_path, source=None):
        source = source or TestIncrementalReadersMutants.make_source()
        ledger = incremental.Ledger(
            path=tmp_path / "state.json", identity=source.identity
        )
        return source, ledger

    def test_ledger_paths_and_load_defaults(self, tmp_path):
        source, ledger = self.make_ledger(tmp_path)
        assert ledger.lockfile.name == "state.json.lock"
        assert ledger.pending.name == "state.json.ack"
        assert ledger.load() == incremental.Settlement(
            checkpoint=incremental.Checkpoint(source=source.identity)
        )
        ledger.path.write_text(
            json.dumps(
                incremental.Settlement(
                    checkpoint=incremental.Checkpoint(source="other")
                ).encode()
            ),
            encoding="utf-8",
        )
        with pytest.raises(incremental.IncrementalError) as caught:
            ledger.load()
        assert caught.value.code == "state_source_mismatch"
        assert caught.value.uri == source.identity
        assert caught.value.details["state_source_identity"] == "other"

    def test_ledger_source_and_batch_mismatches(self, tmp_path):
        ledger = self.make_ledger(tmp_path)[1]
        other = incremental.Replay("kafka://elsewhere/t", ())
        with pytest.raises(incremental.IncrementalError) as caught:
            ledger.read(other)
        assert caught.value.code == "source_mismatch"
        assert caught.value.details["source_identity"] == other.identity
        foreign = incremental.Batch(
            identity="other",
            events=(),
            checkpoint=incremental.Checkpoint(source="other"),
        )
        with pytest.raises(incremental.IncrementalError) as batch_error:
            ledger.commit(foreign)
        assert batch_error.value.code == "batch_source_mismatch"
        assert batch_error.value.details["batch_source_identity"] == "other"
        with pytest.raises(incremental.IncrementalError) as state_error:
            ledger.write(
                incremental.Settlement(
                    checkpoint=incremental.Checkpoint(source="other")
                )
            )
        assert state_error.value.code == "state_source_mismatch"
        assert not ledger.path.exists()
        ack = incremental.Acknowledgement(
            source="other",
            consumer="g",
            events=(),
            checkpoint=incremental.Checkpoint(source="other"),
        )
        with pytest.raises(incremental.IncrementalError) as ack_error:
            ledger.earmark(ack)
        assert ack_error.value.code == "acknowledgement_source_mismatch"
        assert ack_error.value.details["ack_source_identity"] == "other"
        with pytest.raises(incremental.IncrementalError) as writer_error:
            ledger.finalize([], lambda events: None, ack)
        assert writer_error.value.code == "acknowledgement_source_mismatch"

    def test_write_atomically_persists_sorted_json_and_cleans_up(
        self, tmp_path
    ):
        source, ledger = self.make_ledger(tmp_path / "nested")
        state = incremental.Settlement(
            checkpoint=incremental.Checkpoint(
                source=source.identity, sequence=1
            ),
            seen=("a",),
        )
        ledger.write(state)
        text = ledger.path.read_text(encoding="utf-8")
        assert text == json.dumps(state.encode(), sort_keys=True) + "\n"
        assert [p.name for p in ledger.path.parent.iterdir()] == ["state.json"]

    def test_commit_is_idempotent_and_rejects_regression(self, tmp_path):
        source, ledger = self.make_ledger(tmp_path)
        ident = source.identity
        first = incremental.Batch(
            identity=ident,
            events=(self.make_event("a", 4),),
            checkpoint=incremental.Checkpoint(
                source=ident, sequence=4, watermark="2026-01-01T00:00:00+00:00"
            ),
        )
        state = ledger.commit(first)
        assert state.seen == ("a",)
        assert ledger.load() == state
        before = ledger.path.stat().st_mtime_ns
        assert ledger.commit(first) == state
        assert ledger.path.stat().st_mtime_ns == before

        behind = incremental.Batch(
            identity=ident,
            events=(self.make_event("b", 2),),
            checkpoint=incremental.Checkpoint(
                source=ident, sequence=2, watermark="2026-01-01T00:00:00+00:00"
            ),
        )
        with pytest.raises(incremental.IncrementalError) as caught:
            ledger.commit(behind)
        assert caught.value.code == "checkpoint_regression"
        assert caught.value.details["current"]["sequence"] == 4
        assert caught.value.details["candidate"]["sequence"] == 2

        same_point = incremental.Batch(
            identity=ident,
            events=(self.make_event("c", 3),),
            checkpoint=incremental.Checkpoint(
                source=ident, sequence=4, watermark="2026-01-01T00:00:00+00:00"
            ),
        )
        assert ledger.commit(same_point).seen == ("a", "c")

    def test_commit_with_writer_receipt_and_checkpoint(self, tmp_path):
        ledger = self.make_ledger(tmp_path)[1]
        written = []
        events = [
            self.make_event("b", 2, "2026-01-02T00:00:00Z"),
            self.make_event("a", 1, "2026-01-05T00:00:00Z"),
        ]
        receipt = ledger.finalize(events, written.append)

        assert [tuple(e.identifier for e in call) for call in written] == [
            ("a", "b")
        ]
        assert receipt.accepted == ("a", "b")
        assert receipt.duplicates == ()
        assert receipt.checkpoint.sequence == 2
        assert receipt.checkpoint.watermark == "2026-01-05T00:00:00+00:00"
        assert ledger.load().seen == ("a", "b")

        again = ledger.finalize(
            [
                self.make_event("a", 1),
                self.make_event("c", 9, "2026-01-03T00:00:00Z"),
            ],
            written.append,
        )
        assert again.accepted == ("c",)
        assert again.duplicates == ("a",)
        assert again.checkpoint.sequence == 9
        assert again.checkpoint.watermark == "2026-01-05T00:00:00+00:00"

        noop = ledger.finalize([self.make_event("a", 1)], written.append)
        assert noop.accepted == ()
        assert noop.checkpoint == again.checkpoint
        assert len(written) == 2

    def test_commit_with_writer_type_checks_and_failed_writer(self, tmp_path):
        ledger = self.make_ledger(tmp_path)[1]
        with pytest.raises(
            TypeError, match=r"^events must contain Event values$"
        ):
            ledger.finalize(["x"], lambda events: None)
        with pytest.raises(TypeError, match=r"^writer must be callable$"):
            ledger.finalize([], "nope")

        def failing(events):
            raise RuntimeError("sink down")

        with pytest.raises(RuntimeError, match=r"sink down"):
            ledger.finalize([self.make_event("a", 1)], failing)
        assert not ledger.path.exists()

    def test_commit_with_writer_stages_the_acknowledgement_at_the_checkpoint(
        self,
        tmp_path,
    ):
        source, ledger = self.make_ledger(tmp_path)
        ident = source.identity
        stale = incremental.Checkpoint(source=ident, sequence=0)
        ack = incremental.Acknowledgement(
            source=ident, consumer="g", events=("a",), checkpoint=stale
        )
        ledger.finalize([self.make_event("a", 3)], lambda events: None, ack)

        staged = ledger.reclaim()
        assert staged.checkpoint.sequence == 3
        assert staged.consumer == "g"
        text = ledger.pending.read_text(encoding="utf-8")
        assert text == json.dumps(staged.encode(), sort_keys=True) + "\n"
        ledger.retract()
        assert ledger.reclaim() is None
        ledger.retract()

        empty = incremental.Acknowledgement(
            source=ident, consumer="g", events=(), checkpoint=stale
        )
        ledger.finalize([self.make_event("b", 4)], lambda events: None, empty)
        assert ledger.reclaim() is None

    def test_pending_acknowledgement_loading_errors(self, tmp_path):
        source, ledger = self.make_ledger(tmp_path)
        ledger.pending.write_text("{not json", encoding="utf-8")
        with pytest.raises(incremental.IncrementalError) as bad:
            ledger.reclaim()
        assert bad.value.code == "invalid_pending_acknowledgement"
        assert bad.value.details["path"] == str(ledger.pending)
        assert bad.value.uri == source.identity

        foreign = incremental.Acknowledgement(
            source="other",
            consumer="g",
            events=(),
            checkpoint=incremental.Checkpoint(source="other"),
        )
        ledger.pending.write_text(
            json.dumps(foreign.encode()), encoding="utf-8"
        )
        with pytest.raises(incremental.IncrementalError) as mismatch:
            ledger.reclaim()
        assert mismatch.value.code == "acknowledgement_source_mismatch"
        assert mismatch.value.details["ack_source_identity"] == "other"

    @staticmethod
    def make_consumer(tmp_path, events, acknowledge=None, group=" g "):
        source = TestIncrementalReadersMutants.make_source(events)
        source, ledger = TestIncrementalReadersMutants.make_ledger(
            tmp_path, source
        )
        sink = []
        delivered = []
        consumer = incremental.Ingestor(
            source,
            ledger,
            group,
            sink.append,
            acknowledge or delivered.append,
        )
        return consumer, ledger, sink, delivered

    def test_consumer_validation(self, tmp_path):
        source = self.make_source()
        source, ledger = self.make_ledger(tmp_path, source)
        with pytest.raises(
            ValueError, match=r"^consumer_group must not be empty$"
        ):
            incremental.Ingestor(source, ledger, " ", print, print)
        other = incremental.Ledger(path=tmp_path / "o.json", identity="other")
        with pytest.raises(incremental.IncrementalError) as caught:
            incremental.Ingestor(source, other, "g", print, print)
        assert caught.value.code == "source_mismatch"
        assert caught.value.uri == "other"
        assert caught.value.details["source_identity"] == source.identity
        with pytest.raises(TypeError, match=r"^writer must be callable$"):
            incremental.Ingestor(source, ledger, "g", None, print)
        with pytest.raises(TypeError, match=r"^acknowledge must be callable$"):
            incremental.Ingestor(source, ledger, "g", print, None)

    def test_consume_commits_and_acknowledges_everything_seen(self, tmp_path):
        events = [self.make_event("a", 1), self.make_event("b", 2)]
        consumer, ledger, sink, delivered = self.make_consumer(tmp_path, events)
        assert consumer.group == "g"

        done = consumer.consume()
        assert done.group == "g"
        assert done.receipt.accepted == ("a", "b")
        assert done.acknowledged == ("a", "b")
        assert len(sink) == 1
        assert delivered[0].events == ("a", "b")
        assert delivered[0].checkpoint.sequence == 2
        assert ledger.reclaim() is None

        replay = consumer.consume()
        assert replay.receipt.accepted == ()
        assert replay.acknowledged == ("a", "b")
        assert len(sink) == 1

    def test_a_failed_acknowledgement_is_kept_and_retried(self, tmp_path):
        attempts = []

        def flaky(ack):
            attempts.append(ack)
            if len(attempts) == 1:
                raise RuntimeError("broker down")

        consumer, ledger = self.make_consumer(
            tmp_path, [self.make_event("a", 1)], acknowledge=flaky
        )[:2]
        with pytest.raises(incremental.IncrementalError) as caught:
            consumer.consume()
        error = caught.value
        assert error.code == "acknowledgement_failed"
        assert error.uri == consumer.source.uri
        assert error.details["consumer_group"] == "g"
        assert error.details["event_ids"] == ["a"]
        assert isinstance(error.__cause__, RuntimeError)
        assert ledger.reclaim() is not None

        assert consumer.handoff() == ("a",)
        assert ledger.reclaim() is None
        assert consumer.handoff() == ()

    def test_a_pending_acknowledgement_of_another_group_is_refused(
        self, tmp_path
    ):
        consumer, ledger = self.make_consumer(
            tmp_path, [self.make_event("a", 1)]
        )[:2]
        ack = incremental.Acknowledgement(
            source=consumer.source.identity,
            consumer="elsewhere",
            events=("a",),
            checkpoint=incremental.Checkpoint(
                source=consumer.source.identity, sequence=1
            ),
        )
        ledger.earmark(ack)
        with pytest.raises(incremental.IncrementalError) as caught:
            consumer.handoff()
        assert caught.value.code == "consumer_group_mismatch"
        assert caught.value.uri == consumer.source.uri
        assert caught.value.details["pending_group"] == "elsewhere"
