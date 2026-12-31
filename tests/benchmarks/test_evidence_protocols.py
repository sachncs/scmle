"""Claim C7 protocols: the lease and journal models, checked and replayed."""

import dataclasses
import json

import pytest

from benchmarks.evidence import protocols
from scmle.assurance.custody import journal
from scmle.contracts import errors

SMALL = {"horizon": 2, "beats": 0, "crashes": 0}
# The path that once refused a valid holder: a stalled `a` stores an
# already-lapsed lease, `b` takes it over (fence 2), writes and releases
# it. Release stores the lease expired with its fence kept, so `b`'s next
# create fails and it takes the lease over at fence 3 and writes.
REFUSED = (
    "tick",
    "tick",
    "a create",
    "b create",
    "b read",
    "b takeover",
    "b fetch",
    "b hold",
    "b put",
    "b release",
    "b drop",
    "b create",
    "b read",
    "b takeover",
    "b fetch",
    "b hold",
    "b put",
)
# The path that once reused fence one: a released lease is kept, so a
# second drive takes it over at fence 2 instead of creating it afresh.
REUSED = (
    "a create",
    "a fetch",
    "a hold",
    "a put",
    "a release",
    "a drop",
    "a create",
    "a read",
    "a takeover",
)


class Counter(protocols.Model):
    """Counts up or down from zero; three is forbidden."""

    name = "counter"
    links = ()

    def start(self):
        yield 0

    def moves(self, state):
        if state < 5:
            yield "up", state + 1
        if state > 0:
            yield "down", state - 1

    def invariants(self):
        return {"small": lambda s: s < 3, "natural": lambda s: s >= 0}

    def replay(self, path, folder):
        return []

    def scope(self):
        return {}


class TestCustody:
    """The custody model follows `Journal.read`, `Journal.trim` and the head."""

    def test_a_first_append_killed_before_its_head_keeps_the_journal(
        self, tmp_path
    ):
        trace = (
            "recover",
            "prepare",
            "write",
            "crash, 1 of 1 tokens kept",
            "recover",
        )
        for crash in protocols.Journal.CRASHES:
            model = protocols.Custody(crash)
            verdict = protocols.explore(model)
            assert dict(verdict.broken) == {}
            # The trace that once lost the journal: the first line written
            # whole, its head never moved, then recovery.
            states = [next(iter(model.start()))]
            for label in trace:
                moves = dict(model.moves(states[-1]))
                states.append(moves[label])
            path = protocols.Path(labels=trace, states=tuple(states))
            assert not states[-1].lost
            assert model.scan(states[-1]) == [0]
            assert model.replay(path, tmp_path / crash) == []
        # The same trace by hand: the first append reserved its counter
        # before writing, so a journal whose head never moved is read; once
        # the counter moves past the reservation a missing head is refused.
        real = journal.Journal(
            tmp_path / "custody" / "run.jsonl",
            "run",
            location=tmp_path / "counters",
        )
        real.start("config")
        real.head.unlink()
        with pytest.raises(errors.BlockedError, match="has no head"):
            real.read()
        first = json.loads(journal.Lines(real.path).read()[0])["digest"]
        real.counter.reserve(first)
        assert [entry["kind"] for entry in real.read()] == ["started"]

    def test_a_cut_line_is_ignored_and_the_next_append_truncates_it(
        self, tmp_path
    ):
        model = protocols.Custody("power")
        cut = protocols.Shelf(
            tokens=(("line", 0), ("part", 1)),
            synced=2,
            exists=True,
            pc="recover",
            next=0,
            skip=frozenset(),
            acked=1,
            pending=(),
            crashes=0,
            lost=False,
            head=1,
        )
        assert model.scan(cut) == [0]
        assert model.trim(cut.tokens) == (("line", 0),)
        written = model.step(
            dataclasses.replace(cut, pc="write", pending=(("line", 1),))
        )
        assert (written.tokens, written.synced) == (
            (("line", 0), ("line", 1)),
            1,
        )
        # A cut line inside the file, or more lines counted than present,
        # is refused.
        inside = dataclasses.replace(
            cut, tokens=(("part", 1), ("line", 0)), head=1
        )
        assert model.scan(inside) is None
        assert model.scan(dataclasses.replace(cut, head=2)) is None
        # The same by hand: a synced entry, then a second append cut by a
        # power loss before its flush (so before its head moved); the
        # reader ignores the cut line and the next append truncates it.
        real = journal.Journal(
            tmp_path / "custody" / "run.jsonl",
            "run",
            location=tmp_path / "counters",
        )
        real.start("config")
        with real.path.open("ab") as handle:
            handle.write(b'{"kind": "decided", "ga')
        assert [entry["kind"] for entry in real.read()] == ["started"]
        real.decide("g1", True, "reviewer", "after")
        assert [entry.get("gate") for entry in real.read()] == [None, "g1"]

    def test_the_state_counts_of_both_journals(self):
        found = {
            model.name: (verdict.states, list(verdict.broken))
            for model in protocols.models()[2:]
            for verdict in [protocols.explore(model)]
        }
        assert found == {
            "custody journal, kill crashes": (515, []),
            "custody journal, power crashes": (595, []),
            "erasure journal, kill crashes": (121, []),
            "erasure journal, power crashes": (399, []),
        }


class Again(protocols.Erasure):
    """An erasure caller that performs every step again on resume."""

    kind = "again"

    def resume(self, found):
        return frozenset()


class TestEvidenceProtocols:
    """The evidence protocols tests."""

    @staticmethod
    def walk(model, labels):
        """The states a model passes through along the labelled moves."""
        [state] = list(model.start())
        states = [state]
        for label in labels:
            state = dict(model.moves(state))[label]
            states.append(state)
        return states

    def test_explore_gives_the_shortest_counterexample_of_each_invariant(self):
        verdict = protocols.explore(Counter())
        assert verdict.states == 6
        assert verdict.transitions == 10
        assert verdict.depth == 5
        assert list(verdict.broken) == ["small"]
        assert verdict.broken["small"].labels == ("up", "up", "up")
        assert verdict.broken["small"].states == (0, 1, 2, 3)
        assert [path.states[-1] for path in verdict.samples] == [
            5,
            4,
            3,
            2,
            1,
            0,
        ]

    def test_explore_refuses_a_scope_past_its_limit(self):
        with pytest.raises(protocols.BoundError, match="more than 4 states"):
            protocols.explore(Counter(), limit=4)

    def test_tokens_read_as_lines_with_cut_and_lone_lines_unreadable(self):
        tokens = (
            ("line", 0),
            ("part", 1),
            ("end", 0),
            ("line", 2),
            ("part", 3),
            ("line", 4),
            ("part", 5),
        )
        assert protocols.lines(tokens) == [0, None, 2, None, None]
        assert protocols.lines((("end", 0),)) == [None]

    def test_the_full_lease_scopes_are_explored_whole(self):
        distinct, shared = protocols.models()[:2]
        assert protocols.explore(distinct).states == 323806
        assert protocols.explore(shared).states == 322426

    def test_the_lease_never_reuses_a_fence_nor_refuses_a_valid_holder(self):
        model = protocols.Lease(("a", "b"), **SMALL)
        verdict = protocols.explore(model)
        assert verdict.states == 9025
        assert list(verdict.broken) == []
        reused = self.walk(model, REUSED)
        assert reused[6].lock == protocols.Lock("a", 1, 0, 0, None)
        assert reused[7].workers[0].pc == "read"
        assert reused[-1].grants == (1, 2)
        refused = self.walk(model, REFUSED)
        final = refused[-1]
        assert final.grants == (1, 2, 3)
        assert final.refused is False
        assert final.record == protocols.Record(fence=3, writer=1, number=0)
        assert final.lock == protocols.Lock("b", 3, 4, 1, 2)
        assert final.workers[1].pc == "release"

    def test_the_real_executors_follow_the_formerly_broken_lease_paths(
        self, tmp_path
    ):
        model = protocols.Lease(("a", "b"), **SMALL)
        for name, labels in (("reused", REUSED), ("refused", REFUSED)):
            states = self.walk(model, labels)
            path = protocols.Path(tuple(labels), tuple(states))
            assert model.replay(path, tmp_path / name) == [], name

    def test_shared_owner_names_never_let_two_holders_write_interleaved(
        self, tmp_path
    ):
        model = protocols.Lease(("executor", "executor"), **SMALL)
        verdict = protocols.explore(model)
        assert verdict.states == 8905
        assert list(verdict.broken) == []
        labels = (
            "tick",
            "tick",
            "a create",
            "a fetch",
            "a hold",
            "b create",
            "b read",
            "b takeover",
            "b fetch",
            "a put",
            "b hold",
            "b put",
            "b release",
            "b drop",
            "b create",
            "a release",
        )
        states = self.walk(model, labels)
        # `a release` no longer matches the lease `b` released: same owner name,
        # but `b`'s grant token, so `a` leaves it alone and ends its drive.
        assert states[-2].lock == protocols.Lock("executor", 2, 0, 1, None)
        assert states[-1].lock == states[-2].lock
        assert states[-1].workers[0].pc == "create"
        assert states[-1].stale is False
        path = protocols.Path(labels, tuple(states))
        assert model.replay(path, tmp_path) == []

    def test_a_removed_guard_is_caught_and_the_real_code_refuses_its_trace(
        self,
        tmp_path,
    ):
        mutant = protocols.Lease(
            ("a", "b"), guards=frozenset({"stored", "hold"}), **SMALL
        )
        assert mutant.name == "lease, distinct owners, without version"
        verdict = protocols.explore(mutant)
        assert list(verdict.broken) == ["fenced", "exclusive"]
        path = verdict.broken["fenced"]
        assert path.labels == (
            "tick",
            "tick",
            "a create",
            "a fetch",
            "a hold",
            "b create",
            "b read",
            "b takeover",
            "b fetch",
            "b hold",
            "b put",
            "a put",
        )
        assert mutant.replay(path, tmp_path) == [
            "step 12: record [2, 1], model [1, 0]"
        ]

    def test_a_crash_and_a_renewal_replay_against_the_real_code(self, tmp_path):
        model = protocols.Lease(("a", "b"), horizon=2, rounds=1)
        verdict = protocols.explore(model)
        assert verdict.states == 6451
        labels = [label for path in verdict.samples for label in path.labels]
        assert {"a crash", "a beat", "a renew", "tick"} <= set(labels)
        for number, path in enumerate(verdict.samples):
            assert model.replay(path, tmp_path / str(number)) == [], path.labels

    def test_a_caller_that_appends_again_breaks_single(self, tmp_path):
        model = Again("kill")
        verdict = protocols.explore(model)
        assert list(verdict.broken) == ["single"]
        path = verdict.broken["single"]
        assert path.labels == (
            "recover",
            "prepare",
            "write",
            "crash, 1 of 1 tokens kept",
            "recover",
            "prepare",
            "write",
        )
        assert protocols.twice(path.states[-1].tokens) == [0]
        # The real journal takes the second line; its reader keys it away.
        assert model.replay(path, tmp_path) == []

    def test_the_custody_caller_decides_every_gate_again_on_resume(self):
        model = protocols.Custody("kill")
        assert "single" not in model.invariants()
        state = next(iter(model.start()))
        for label in ("recover", "prepare", "write", "sync", "ack"):
            state = dict(model.moves(state))[label]
        crashed = dict(model.moves(state))["crash, 1 of 1 tokens kept"]
        resumed = model.step(crashed)
        assert (resumed.pc, resumed.next, resumed.skip) == (
            "prepare",
            0,
            frozenset(),
        )
        erasure = protocols.Erasure("kill")
        kept = dataclasses.replace(crashed, skip=frozenset())
        assert erasure.step(kept).next == 1
        assert erasure.step(kept).skip == frozenset({0})

    def test_confront_keys_only_a_distinct_journal(self, tmp_path):
        doubled = dataclasses.replace(
            next(iter(protocols.Custody("kill").start())),
            tokens=(("line", 0), ("line", 0)),
            exists=True,
            head=2,
        )
        custody = protocols.Custody("kill")
        real = custody.open(tmp_path / "custody")
        custody.append(real, 0)
        assert custody.confront(real, doubled, "prepare", 3) == [
            "step 3 (prepare): read [0], model [0, 0]"
        ]
        erasure = protocols.Erasure("kill")
        ledger = erasure.open(tmp_path / "erasure")
        erasure.append(ledger, 0)
        assert erasure.confront(ledger, doubled, "prepare", 3) == []

    def test_the_journals_replay_every_sample_against_the_real_code(
        self, tmp_path
    ):
        for model in protocols.models()[2:]:
            verdict = protocols.explore(model)
            for number, path in enumerate(verdict.samples):
                folder = tmp_path / f"{model.kind}-{model.crash}-{number}"
                assert model.replay(path, folder) == [], (
                    model.name,
                    path.labels,
                )

    def test_an_unknown_crash_kind_is_refused(self):
        with pytest.raises(errors.InputError, match="crash is one of"):
            protocols.Erasure("flood")
        assert protocols.Journal.CRASHES == ("kill", "power")

    def test_every_link_resolves_and_a_moved_one_does_not(self):
        for model in protocols.models():
            assert all(link.resolve() for link in model.links), model.name
        assert {link.action for link in protocols.Lease.links} == {
            *protocols.Lease.ACTIONS,
            "expiry",
        }
        for model in protocols.models()[2:]:
            actions = {link.action for link in model.links}
            assert actions == set(protocols.Journal.ACTIONS), model.name
        moved = protocols.Link("x", protocols.LEASES + ".hold", "no such text")
        gone = protocols.Link("x", "scmle.nowhere:Thing", "text")
        assert not moved.resolve()
        assert not gone.resolve()

    def test_the_models_cover_both_owner_namings_and_both_crash_kinds(self):
        assert [model.name for model in protocols.models()] == [
            "lease, distinct owners",
            "lease, shared owners",
            "custody journal, kill crashes",
            "custody journal, power crashes",
            "erasure journal, kill crashes",
            "erasure journal, power crashes",
        ]
        assert protocols.models()[0].scope() == {
            "owners": ["a", "b"],
            "guards": ["hold", "stored", "version"],
            "ticks": 2,
            "horizon": 3,
            "rounds": 2,
            "writes": 1,
            "beats": 1,
            "crashes": 1,
        }

    @staticmethod
    def record(holds=True, diverged=(), linked=True):
        outcome = {"holds": holds}
        if not holds:
            outcome.update(counterexample=["tick"], diverged=list(diverged))
        return {
            "model": "toy",
            "invariants": {"safe": outcome},
            "samples": {"paths": 1, "steps": 1, "diverged": []},
            "links": {"a -> m:f": linked},
        }

    def test_the_verdict_needs_faithful_models_and_no_counterexample(self):
        assert protocols.decide([self.record()]) == "pass"
        assert (
            protocols.decide([self.record(), self.record(holds=False)])
            == "fail"
        )
        diverging = self.record(holds=False, diverged=["step 1: lock"])
        assert protocols.decide([diverging]) == "not measured"
        assert protocols.decide([self.record(linked=False)]) == "not measured"
        sampled = self.record()
        sampled["samples"]["diverged"] = [["step 2: record"]]
        assert protocols.decide([sampled]) == "not measured"

    def test_a_stored_document_decides_only_for_this_code(self):
        document = {
            "code": protocols.digest(),
            "complete": True,
            "models": [
                self.record(),
                {**self.record(holds=False), "model": "lease"},
            ],
            "verdict": "fail",
        }
        assert protocols.problems(document) == []
        assert protocols.summary(document) == (
            "toy: all hold; lease: safe fail",
            "fail",
        )
        stale = {**document, "code": "0", "complete": False}
        assert protocols.problems(stale) == [
            "protocols: measured on other code",
            "protocols: not every model was checked",
        ]
        assert protocols.summary(stale)[1] == "not measured"

    def test_the_cli_checks_and_shows(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(protocols, "PATH", tmp_path / "protocols.json")
        assert protocols.main(["--check"]) == 1
        assert json.loads(capsys.readouterr().out) == {
            "ok": False,
            "problems": ["protocols: protocols.json is missing"],
        }
        assert protocols.summary() == ("no measurement", "not measured")
        shown = ["--show", "--model", "erasure journal, kill crashes"]
        assert protocols.main(shown) == 0
        document = json.loads(capsys.readouterr().out)
        assert document["complete"] is False
        assert document["verdict"] == "not measured"
        assert document["models"][0]["invariants"] == {
            "kept": {"holds": True},
            "single": {"holds": True},
        }
        assert document["models"][0]["samples"]["diverged"] == []
        assert not (tmp_path / "protocols.json").exists()
        with pytest.raises(SystemExit):
            protocols.main(["--show", "--model", "nothing"])
        with pytest.raises(SystemExit):
            protocols.main(
                ["--write", "--model", "erasure journal, kill crashes"]
            )

    @staticmethod
    def cheap():
        return (
            protocols.Lease(("a", "b"), **SMALL),
            protocols.Custody("kill"),
            protocols.Custody("power"),
            protocols.Erasure("kill"),
            protocols.Erasure("power"),
        )

    def test_a_complete_measurement_decides_and_is_written(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.setattr(protocols, "models", self.cheap)
        document = protocols.measure()
        assert document["complete"] is True
        # Every model holds every invariant, the custody journal included (a
        # first append reserves its counter before it writes its line).
        held = {
            record["model"]: all(
                outcome["holds"] for outcome in record["invariants"].values()
            )
            for record in document["models"]
        }
        assert held["lease, distinct owners"] is True
        assert held["custody journal, power crashes"] is True
        assert all(held.values())
        assert document["verdict"] == "pass"
        assert [record["model"] for record in document["models"]] == [
            model.name for model in self.cheap()
        ]
        assert all(
            record["samples"]["diverged"] == [] for record in document["models"]
        )
        monkeypatch.setattr(protocols, "PATH", tmp_path / "protocols.json")
        assert protocols.main(["--write"]) == 0
        written = json.loads((tmp_path / "protocols.json").read_text())
        assert json.loads(capsys.readouterr().out) == written
        assert written["verdict"] == "pass"
        assert protocols.main(["--check"]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "ok": True,
            "problems": [],
        }
