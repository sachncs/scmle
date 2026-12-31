"""Behavioural tests for incremental sources, the ledger and the consumer."""

import json

import pytest

from scmle.contracts import errors
from scmle.data.readers import connectors
from scmle.data.readers.incremental import consumer
from scmle.data.readers.incremental import evidence
from scmle.data.readers.incremental import sources
from scmle.data.readers.incremental import store
from scmle.data.readers.incremental import timeline

URI = "memory://events"


class TestUnitIncremental:
    """The unit incremental tests."""

    @staticmethod
    def event(identifier, sequence, minute=0):
        return timeline.Event(
            identifier=identifier,
            sequence=sequence,
            occurred=f"2026-01-01T00:{minute:02d}:00+00:00",
            payload={"v": sequence},
        )

    @staticmethod
    def replay(*events, policy=timeline.Lateness.REJECT):
        return sources.Replay(URI, events, policy)

    @staticmethod
    def identity():
        return connectors.Locator.canonicalize(URI).identify()

    @staticmethod
    def ledger(tmp_path, source_identity=None):
        return store.Ledger(
            path=tmp_path / "state.json",
            identity=source_identity or TestUnitIncremental.identity(),
        )

    def test_a_source_canonicalises_its_uri_and_policy(self):
        source = sources.Replay("MEMORY://events", [], "drop")
        assert source.uri == "memory://events"
        assert source.identity == self.identity()
        assert source.policy.lateness is timeline.Lateness.DROP
        with pytest.raises(ValueError, match="nope"):
            sources.Replay(URI, [], "nope")

    def test_rebind_defaults_and_rejects_foreign_checkpoints(self):
        source = self.replay()
        fresh = source.rebind(None)
        assert (fresh.source, fresh.sequence, fresh.watermark) == (
            self.identity(),
            0,
            "",
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            source.rebind(timeline.Checkpoint(source="src_other", sequence=1))
        assert raised.value.code == "checkpoint_mismatch"

    def test_select_events_orders_bounds_and_advances(self):
        source = self.replay(
            self.event("b", 2, 5), self.event("a", 1, 9), self.event("c", 3, 1)
        )
        batch = source.read(limit=2)
        assert batch.identities == ("a", "b")
        assert batch.more
        assert batch.checkpoint.sequence == 2
        assert batch.checkpoint.watermark == "2026-01-01T00:09:00+00:00"
        rest = source.read(batch.checkpoint, batch.identities, 5)
        assert rest.identities == ("c",)
        assert not rest.more
        assert rest.duplicates == ("a", "b")
        assert rest.checkpoint.watermark == "2026-01-01T00:09:00+00:00"

    def test_select_events_keeps_the_checkpoint_when_nothing_is_new(self):
        source = self.replay(self.event("a", 1))
        checkpoint = timeline.Checkpoint(
            source=self.identity(),
            sequence=1,
            watermark="2026-01-01T00:30:00+00:00",
        )
        batch = source.read(checkpoint, ("a",))
        assert batch.events == ()
        assert batch.checkpoint == checkpoint
        assert batch.duplicates == ("a",)
        assert not batch.more

    def test_select_events_marks_repeats_in_one_poll_as_duplicates(self):
        batch = self.replay(self.event("a", 1), self.event("a", 2)).read()
        assert batch.identities == ("a",)
        assert batch.duplicates == ("a",)

    def test_select_events_validates_inputs(self):
        source = self.replay()
        with pytest.raises(errors.InputError, match="limit"):
            source.select([], limit=0)
        with pytest.raises(errors.KindError, match="Event values"):
            source.select(["x"])

    @pytest.mark.parametrize(
        ("policy", "selected", "late"),
        [
            (timeline.Lateness.DROP, ("b",), ("a",)),
            (timeline.Lateness.ACCEPT, ("a", "b"), ("a",)),
        ],
    )
    def test_late_events_follow_the_policy(self, policy, selected, late):
        source = self.replay(
            self.event("a", 2), self.event("b", 3), policy=policy
        )
        checkpoint = timeline.Checkpoint(source=self.identity(), sequence=2)
        batch = source.read(checkpoint)
        assert batch.identities == selected
        assert batch.late == late
        assert batch.checkpoint.sequence == 3

    def test_a_late_event_is_rejected_by_default(self):
        source = self.replay(self.event("a", 2))
        with pytest.raises(timeline.IncrementalError) as raised:
            source.read(timeline.Checkpoint(source=self.identity(), sequence=2))
        assert raised.value.code == "late_event"
        assert raised.value.details["checkpoint_sequence"] == 2
        accepted = self.replay(self.event("a", 3)).read(
            timeline.Checkpoint(source=self.identity(), sequence=2)
        )
        assert accepted.identities == ("a",)

    def test_an_accepted_late_event_never_moves_the_checkpoint_back(self):
        source = self.replay(
            self.event("a", 1), policy=timeline.Lateness.ACCEPT
        )
        batch = source.read(
            timeline.Checkpoint(source=self.identity(), sequence=5)
        )
        assert batch.checkpoint.sequence == 5

    def test_a_sequence_source_can_use_a_factory(self):
        produced = [self.event("a", 1)]
        source = sources.Replay(URI, lambda: tuple(produced))
        assert source.read().identities == ("a",)
        produced.append(self.event("b", 2))
        assert source.read().identities == ("a", "b")

    def test_a_stream_polls_through_its_reader(self):
        calls = []

        def poll(uri, checkpoint, limit):
            calls.append((uri, checkpoint.sequence, limit))
            return [self.event("a", 1), self.event("b", 2)]

        source = sources.Stream(
            " kafka://t ", poll, budget=connectors.Retries(limit=0)
        )
        batch = source.read(limit=2)
        assert batch.identities == ("a", "b")
        assert calls == [("kafka://t", 0, 2)]
        with pytest.raises(timeline.IncrementalError) as raised:
            source.read(limit=1)
        assert raised.value.code == "batch_limit_exceeded"
        with pytest.raises(errors.InputError, match="limit"):
            source.poll(source.rebind(None), 0)
        with pytest.raises(timeline.IncrementalError) as raised:
            source.unconsumed()
        assert raised.value.code == "bounded_poll_required"
        assert source.budget == connectors.Retries(limit=0)
        assert sources.Stream("kafka://t", poll).budget == connectors.Retries()

    def test_a_stream_validates_its_configuration(self):
        with pytest.raises(connectors.SchemeError):
            sources.Stream("http://t", lambda *a: [])
        with pytest.raises(errors.KindError, match="callable"):
            sources.Stream("kafka://t", None)

    def test_a_failing_stream_poll_is_retried_then_reported(self):
        calls = []

        def poll(uri, checkpoint, limit):
            calls.append(1)
            raise OSError("down")

        source = sources.Stream(
            "kafka://t", poll, budget=connectors.Retries(limit=1)
        )
        with pytest.raises(connectors.RetryError):
            source.read()
        assert len(calls) == 2

    def test_publish_writes_sorted_json_and_cleans_up(self, tmp_path):
        target = tmp_path / "deep" / "state.json"
        store.Ledger.publish(target, {"b": 1, "a": 2})
        assert target.read_text() == '{"a": 2, "b": 1}\n'
        with pytest.raises(TypeError):
            store.Ledger.publish(target, {"a": object()})
        assert sorted(p.name for p in target.parent.iterdir()) == ["state.json"]
        assert json.loads(target.read_text()) == {"a": 2, "b": 1}

    def test_partition_separates_unseen_and_duplicate_events(self):
        accepted, duplicates = evidence.Settlement(
            checkpoint=timeline.Checkpoint(source=self.identity()), seen=("c",)
        ).partition(
            [
                self.event("b", 2),
                self.event("a", 1),
                self.event("b", 3),
                self.event("c", 4),
            ]
        )
        assert [e.identifier for e in accepted] == ["a", "b"]
        assert [e.sequence for e in accepted] == [1, 2]
        assert duplicates == {"c"}

    def test_a_ledger_loads_an_empty_state(self, tmp_path):
        state = self.ledger(tmp_path).load()
        assert state.checkpoint == timeline.Checkpoint(source=self.identity())
        assert state.seen == ()

    def test_a_ledger_commits_and_refuses_regressions(self, tmp_path):
        book = self.ledger(tmp_path)
        batch = self.replay(self.event("a", 1), self.event("b", 2)).read()
        state = book.commit(batch)
        assert state.seen == ("a", "b")
        assert state.checkpoint.sequence == 2
        assert book.load() == state
        assert book.commit(batch) == state
        behind = timeline.Batch(
            identity=self.identity(),
            events=(self.event("z", 1),),
            checkpoint=timeline.Checkpoint(source=self.identity(), sequence=1),
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            book.commit(behind)
        assert raised.value.code == "checkpoint_regression"
        foreign = timeline.Batch(
            identity="src_x",
            events=(),
            checkpoint=timeline.Checkpoint(source="src_x"),
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            book.commit(foreign)
        assert raised.value.code == "batch_source_mismatch"

    def test_a_ledger_rejects_foreign_state_and_sources(self, tmp_path):
        book = self.ledger(tmp_path)
        with pytest.raises(timeline.IncrementalError) as raised:
            book.write(
                evidence.Settlement(
                    checkpoint=timeline.Checkpoint(source="src_other")
                )
            )
        assert raised.value.code == "state_source_mismatch"
        self.ledger(tmp_path, "src_other").write(
            evidence.Settlement(
                checkpoint=timeline.Checkpoint(source="src_other")
            )
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            book.load()
        assert raised.value.code == "state_source_mismatch"
        with pytest.raises(timeline.IncrementalError) as raised:
            book.read(sources.Replay("memory://other", []))
        assert raised.value.code == "source_mismatch"

    def test_read_batch_uses_the_durable_state(self, tmp_path):
        book = self.ledger(tmp_path)
        source = self.replay(self.event("a", 1), self.event("b", 2))
        book.commit(source.read(limit=1))
        batch = book.read(source)
        assert batch.identities == ("b",)
        assert batch.duplicates == ("a",)

    def test_finalize_writes_only_unseen_events(self, tmp_path):
        book = self.ledger(tmp_path)
        written = []
        receipt = book.finalize(
            [self.event("b", 2, 3), self.event("a", 1, 1)], written.append
        )
        assert [e.identifier for e in written[0]] == ["a", "b"]
        assert receipt.accepted == ("a", "b")
        assert receipt.duplicates == ()
        assert receipt.checkpoint.sequence == 2
        assert receipt.checkpoint.watermark == "2026-01-01T00:03:00+00:00"
        again = book.finalize(
            [self.event("a", 1), self.event("c", 3)], written.append
        )
        assert [e.identifier for e in written[1]] == ["c"]
        assert again.accepted == ("c",)
        assert again.duplicates == ("a",)
        idle = book.finalize([self.event("a", 1)], written.append)
        assert len(written) == 2
        assert idle.accepted == ()
        assert idle.checkpoint == again.checkpoint

    def test_finalize_accepts_a_repeat_within_one_call(self, tmp_path):
        written = []
        book = self.ledger(tmp_path)
        receipt = book.finalize(
            [self.event("a", 1), self.event("a", 1)], written.append
        )
        assert receipt.accepted == ("a",)
        assert receipt.duplicates == ()
        assert [e.identifier for e in written[0]] == ["a"]
        again = book.finalize(
            [self.event("a", 1), self.event("a", 2)], written.append
        )
        assert again.accepted == ()
        assert again.duplicates == ("a",)

    def test_finalize_leaves_the_ledger_unchanged_when_the_writer_fails(
        self, tmp_path
    ):
        book = self.ledger(tmp_path)

        def failing(events):
            raise RuntimeError("sink down")

        with pytest.raises(RuntimeError, match="sink down"):
            book.finalize([self.event("a", 1)], failing)
        assert not book.path.exists()

    def test_finalize_validates_its_inputs(self, tmp_path):
        book = self.ledger(tmp_path)
        with pytest.raises(errors.KindError, match="Event values"):
            book.finalize(["x"], print)
        with pytest.raises(errors.KindError, match="writer"):
            book.finalize([], None)
        foreign = evidence.Acknowledgement(
            source="src_x",
            consumer="g",
            events=("a",),
            checkpoint=timeline.Checkpoint(source="src_x"),
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            book.finalize([], print, foreign)
        assert raised.value.code == "acknowledgement_source_mismatch"

    def test_finalize_stages_an_acknowledgement_at_the_new_checkpoint(
        self, tmp_path
    ):
        book = self.ledger(tmp_path)
        ack = evidence.Acknowledgement(
            source=self.identity(),
            consumer="g",
            events=("a",),
            checkpoint=timeline.Checkpoint(source=self.identity()),
        )
        book.finalize([self.event("a", 4)], lambda events: None, ack)
        staged = book.reclaim()
        assert staged.events == ("a",)
        assert staged.checkpoint.sequence == 4
        book.retract()
        assert book.reclaim() is None
        book.retract()
        empty = evidence.Acknowledgement(
            source=self.identity(),
            consumer="g",
            events=(),
            checkpoint=timeline.Checkpoint(source=self.identity()),
        )
        book.finalize([], lambda events: None, empty)
        assert book.reclaim() is None

    def test_reclaim_rejects_bad_staged_files(self, tmp_path):
        book = self.ledger(tmp_path)
        book.pending.write_text("{not json")
        with pytest.raises(timeline.IncrementalError) as raised:
            book.reclaim()
        assert raised.value.code == "invalid_pending_acknowledgement"
        other = evidence.Acknowledgement(
            source="src_x",
            consumer="g",
            events=("a",),
            checkpoint=timeline.Checkpoint(source="src_x"),
        )
        store.Ledger.publish(book.pending, other.encode())
        with pytest.raises(timeline.IncrementalError) as raised:
            book.reclaim()
        assert raised.value.code == "acknowledgement_source_mismatch"
        with pytest.raises(timeline.IncrementalError) as raised:
            book.earmark(other)
        assert raised.value.code == "acknowledgement_source_mismatch"

    def test_an_ingestor_validates_its_configuration(self, tmp_path):
        # Enforces website/src/pages/docs/data.astro:17.
        source = self.replay()
        book = self.ledger(tmp_path)
        with pytest.raises(errors.InputError, match="consumer_group"):
            consumer.Ingestor(source, book, " ", print, print)
        with pytest.raises(timeline.IncrementalError) as raised:
            consumer.Ingestor(
                source, self.ledger(tmp_path, "src_x"), "g", print, print
            )
        assert raised.value.code == "source_mismatch"
        with pytest.raises(errors.KindError, match="writer"):
            consumer.Ingestor(source, book, "g", None, print)
        with pytest.raises(errors.KindError, match="acknowledge"):
            consumer.Ingestor(source, book, "g", print, None)
        assert consumer.Ingestor(source, book, " g ", print, print).group == (
            "g"
        )

    def test_consume_commits_writes_and_acknowledges(self, tmp_path):
        written, acknowledged = [], []
        ingestor = consumer.Ingestor(
            self.replay(self.event("a", 1), self.event("b", 2)),
            self.ledger(tmp_path),
            "g",
            written.append,
            acknowledged.append,
        )
        result = ingestor.consume(limit=1)
        assert result.receipt.accepted == ("a",)
        assert result.acknowledged == ("a",)
        assert result.group == "g"
        assert acknowledged[0].consumer == "g"
        assert acknowledged[0].checkpoint.sequence == 1
        second = ingestor.consume()
        assert second.receipt.accepted == ("b",)
        assert second.acknowledged == ("a", "b")
        assert len(written) == 2
        idle = ingestor.consume()
        assert idle.receipt.accepted == ()
        assert idle.acknowledged == ("a", "b")

    def test_a_failed_acknowledgement_is_kept_for_retry(self, tmp_path):
        state = {"fail": True}
        delivered = []

        def acknowledge(ack):
            if state["fail"]:
                raise ConnectionError
            delivered.append(ack.events)

        book = self.ledger(tmp_path)
        ingestor = consumer.Ingestor(
            self.replay(self.event("a", 1)),
            book,
            "g",
            lambda events: None,
            acknowledge,
        )
        with pytest.raises(timeline.IncrementalError) as raised:
            ingestor.consume()
        assert raised.value.code == "acknowledgement_failed"
        assert raised.value.details["event_ids"] == ["a"]
        assert book.reclaim().events == ("a",)
        state["fail"] = False
        assert ingestor.handoff() == ("a",)
        assert delivered == [("a",)]
        assert ingestor.handoff() == ()

    def test_handoff_refuses_another_groups_acknowledgement(self, tmp_path):
        book = self.ledger(tmp_path)
        book.earmark(
            evidence.Acknowledgement(
                source=self.identity(),
                consumer="other",
                events=("a",),
                checkpoint=timeline.Checkpoint(source=self.identity()),
            )
        )
        ingestor = consumer.Ingestor(self.replay(), book, "g", print, print)
        with pytest.raises(timeline.IncrementalError) as raised:
            ingestor.handoff()
        assert raised.value.code == "consumer_group_mismatch"
        assert raised.value.details["pending_group"] == "other"
