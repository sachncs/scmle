"""Access attempts: code that receives only the exploration view.

The build fails if anything reachable from the `View` (attributes,
containers, DataFrame values, pickles, the open log) gives access to the rows
of `C`, or to the object that can release them.
"""

import json
import pickle
import typing

import numpy
import pandas

from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
import scmle.assurance.custody.vault
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from tests.unit.test_charter_contracts import CharterContracts

SENTINEL = "sentinel"


class Built(typing.NamedTuple):
    frame: pandas.DataFrame
    outcome: pipeline.Outcome
    vault: sealed.Vault
    log: sealed.Journal


class CustodyAccess:
    """Fixtures and helpers the custody access tests share."""

    @staticmethod
    def build():
        rng = numpy.random.default_rng(11)
        rows = 2000
        frame = pandas.DataFrame(
            {
                "x": rng.normal(size=rows),
                SENTINEL: numpy.arange(rows, dtype=float) + 0.123456,
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            validation=tasks.Validation(strategy="stratified", seed=3),
        )
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(frame)
        log = sealed.Journal()
        vault = sealed.Vault(log, process=True)
        outcome = pipeline.Sealing(
            charter=CharterContracts.make_charter(effect=0.3, quota=5),
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            digest="8" * 64,
            vault=vault,
        ).sequester()
        return Built(frame, outcome, vault, log)


class TestCustodyAccess:
    """The custody access tests."""

    @staticmethod
    def reachable(root, limit=200_000):
        """Every object reachable from `root` through attributes and containers."""
        seen: dict[int, object] = {}
        stack = [root]
        while stack and len(seen) < limit:
            item = stack.pop()
            if id(item) in seen:
                continue
            seen[id(item)] = item
            if isinstance(item, dict):
                stack.extend(item.keys())
                stack.extend(item.values())
            elif isinstance(item, list | tuple | set | frozenset):
                stack.extend(item)
            elif isinstance(item, pandas.DataFrame | pandas.Series):
                continue
            else:
                stack.extend(getattr(item, "__dict__", {}).values())
                for cls in type(item).__mro__:
                    stack.extend(
                        getattr(item, name)
                        for name in getattr(cls, "__slots__", ())
                        if hasattr(item, name)
                    )
        return list(seen.values())

    def test_the_view_reaches_no_sealed_object_or_token(self):
        # Enforces docs/GLOSSARY.md:305.
        # Enforces website/src/learn/glossary.html:155.
        # Enforces website/src/pages/docs/threat-model.astro:24.
        built = CustodyAccess.build()
        outcome, vault = built.outcome, built.vault
        tokens = {s.mint() for s in vault.sets.values()}
        objects = self.reachable(outcome.view)
        assert not any(
            isinstance(
                o,
                sealed.Locker
                | sealed.Vault
                | sealed.Journal
                | scmle.assurance.custody.vault.Vault
                | splitters.Lockbox,
            )
            for o in objects
        )
        assert not any(isinstance(o, str) and o in tokens for o in objects)
        vault.close()

    def test_the_view_holds_no_row_of_the_confirmation_set(self):
        built = CustodyAccess.build()
        frame, outcome, vault = built.frame, built.outcome, built.vault
        held_rows = set(
            frame[SENTINEL].iloc[list(vault.sets["C"].ids)].tolist()
        )
        view_values = set(outcome.view.features[SENTINEL].tolist())
        assert held_rows and view_values.isdisjoint(held_rows)
        assert set(outcome.view.ids).isdisjoint(vault.sets["C"].ids)
        vault.close()

    def test_pickling_the_view_leaks_neither_rows_nor_tokens(self):
        built = CustodyAccess.build()
        frame, outcome, vault = built.frame, built.outcome, built.vault
        blob = pickle.dumps(outcome.view)
        for token in (s.mint() for s in vault.sets.values()):
            assert token.encode() not in blob
        restored = pickle.loads(blob)  # nosec B301 - our own bytes
        held = set(frame[SENTINEL].iloc[list(vault.sets["C"].ids)].tolist())
        assert set(restored.features[SENTINEL].tolist()).isdisjoint(held)
        vault.close()

    def test_the_open_log_and_manifest_hold_ids_but_never_values(self):
        # Enforces website/src/pages/docs/artifacts.astro:23.
        frame, outcome, vault, log = CustodyAccess.build()
        held = vault.sets["C"]
        held.commit("claims-1", "ledger-1")
        held.open(held.mint(), "confirmation", "claims-1", "ledger-1")
        text = json.dumps(log.entries) + json.dumps(outcome.manifest.encode())
        for value in frame[SENTINEL].iloc[list(held.ids)].head(50):
            assert repr(float(value)) not in text
        vault.close()

    def test_the_orchestrator_process_keeps_only_the_ids(self):
        # Enforces docs/GLOSSARY.md:305.
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:138.
        # Enforces website/src/learn/glossary.html:155.
        # Enforces website/src/learn/what-scmle-cannot-do.html:28-29.
        # Enforces website/src/pages/docs/qualification.astro:7.
        built = CustodyAccess.build()
        outcome, vault = built.outcome, built.vault
        held = vault.sets["C"]
        assert isinstance(held.locked, scmle.assurance.custody.vault.Vault)
        assert not hasattr(held.locked, "features")
        assert not hasattr(held.locked, "target")
        assert held.ids == outcome.manifest.sets.confirmation
        vault.close()

    def test_a_second_open_is_refused_and_both_attempts_are_logged(self):
        # Enforces website/src/pages/docs/qualification.astro:7.
        # Enforces website/src/pages/docs/qualification.astro:80.
        # Enforces website/src/pages/docs/threat-model.astro:24.
        built = CustodyAccess.build()
        vault, log = built.vault, built.log
        held = vault.sets["C"]
        held.commit("claims-1", "ledger-1")
        token = held.mint()
        held.open(token, "confirmation", "claims-1", "ledger-1")
        try:
            held.open(token, "exploration", "claims-1", "ledger-1")
        except errors.LeakageError:
            pass
        else:
            raise AssertionError("a sealed set opened twice")
        events = [(e["event"], e["actor"]) for e in log.entries]
        assert ("open", "confirmation") in events
        assert ("denied", "exploration") in events
        log.verify()
        vault.close()

    def test_a_release_for_a_different_selection_is_refused_by_the_vault(self):
        # Enforces website/src/pages/docs/threat-model.astro:32.
        built = CustodyAccess.build()
        held, log = built.vault.sets["C"], built.log
        held.commit("claims-1", "ledger-1")
        token = held.mint()
        try:
            held.open(token, "exploration", "claims-1", "ledger-OTHER")
        except errors.LeakageError:
            pass
        else:
            raise AssertionError("opened for another ledger state")
        assert not held.opened
        held.open(token, "confirmation", "claims-1", "ledger-1")
        events = [(e["event"], e["actor"]) for e in log.entries]
        assert ("denied", "exploration") in events
        assert ("open", "confirmation") in events
        log.verify()
        built.vault.close()
