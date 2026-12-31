"""The structure regressions of the last wave, in the files this task owns.

`scripts/structure.py` went over budget: `executor.leases.Leases` grew past
the class limit, and `usage.Register` and `defaults.Confined.enrol` added loose
`dict[str, Any]` annotations. These tests pin the fixes: the lease class is
split by responsibility (the heartbeat lives in `heartbeat.Heartbeat`), a
register entry is typed as text fields, and an entry that is not a JSON
object of text fields is refused as unreadable (fail closed).
"""

import ast
import importlib.util
import inspect
import json
import pathlib
import textwrap

import pytest

from scmle.assurance.ledger import usage
from scmle.contracts import signing
from scmle.pipeline.stages import defaults
from scmle.workflow.executor import heartbeat
from scmle.workflow.executor import leases
from scmle.workflow.executor import steps

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "structure.py"
DIGEST = "k" * 64
OWNED = (
    ROOT / "scmle" / "assurance" / "ledger" / "usage.py",
    ROOT / "scmle" / "pipeline" / "stages" / "defaults.py",
)


class TestStructureOwned:
    """The structure owned tests."""

    @staticmethod
    def load():
        """Imports the structure script, since `scripts/` is not a package."""
        spec = importlib.util.spec_from_file_location("structure", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @pytest.fixture(autouse=True)
    def isolated(self, tmp_path, monkeypatch):
        """Points the durable register at a fresh folder, with no key."""
        monkeypatch.setenv(usage.STORE, str(tmp_path / "state" / "register"))
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)

    def test_the_lease_class_is_within_the_class_limit(self):
        module = self.load()
        tree = ast.parse(textwrap.dedent(inspect.getsource(leases.Leases)))
        assert module.span(tree.body[0]) <= module.limits()["class"]

    def test_the_steps_still_renew_their_lease_by_a_heartbeat(self):
        assert issubclass(steps.Steps, heartbeat.Heartbeat)
        assert issubclass(heartbeat.Heartbeat, leases.Leases)
        assert callable(steps.Steps.pulse) and callable(steps.Steps.beat)

    def test_the_owned_files_hold_no_loose_dicts(self):
        pattern = self.load().LOOSE
        for path in OWNED:
            assert pattern.findall(path.read_text(encoding="utf-8")) == [], path

    def test_a_register_entry_is_text_fields(self, tmp_path):
        register = usage.Register(tmp_path, DIGEST, "one", {"data": "d"})
        body = register.body()
        assert all(isinstance(value, str) for value in body.values())
        assert body["run"] == "one" and body["data"] == "d"

    def test_an_entry_with_a_non_text_field_is_refused(self, tmp_path):
        register = usage.Register(tmp_path, DIGEST, "one")
        assert register.record() is None
        fields = json.loads(register.entry.read_text(encoding="utf-8"))
        fields["token"] = 7
        for path in (register.entry, *register.copies):
            path.write_text(json.dumps(fields), encoding="utf-8")
        reason = usage.Register(tmp_path, DIGEST, "one").record()
        assert reason is not None and "unreadable" in reason

    def test_an_entry_that_is_not_an_object_is_refused(self, tmp_path):
        register = usage.Register(tmp_path, DIGEST, "one")
        assert register.record() is None
        for path in (register.entry, *register.copies):
            path.write_text('["run"]', encoding="utf-8")
        reason = usage.Register(tmp_path, DIGEST, "one").record()
        assert reason is not None and "unreadable" in reason

    def test_a_confined_instance_keeps_its_slots_and_attributes(self):
        class Slotted(defaults.interface.Stage):
            __slots__ = ("depth",)

            def describe(self, board):
                return "slotted"

            def execute(self, board):
                return None

        item = Slotted()
        item.depth = 3
        item.note = "kept"
        confined = defaults.Confined.enrol(item)
        assert isinstance(confined, defaults.Confined)
        assert (confined.depth, confined.note) == (3, "kept")
        assert type(confined).makes is None
        assert type(confined).recorded == "Slotted"
