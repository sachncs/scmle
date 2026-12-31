"""The phase 6 close map for the models lane is well formed.

`scripts/renames/close_lanemodels.toml` renames the compound names left in
scmle/evaluation, scmle/models, scmle/inference and scmle/serving, and
lists in `[review]` every one it keeps, old name first, with a reason.
These checks are static; rename.py's dry run proves the map resolves.
"""

import builtins
import collections
import importlib.util
import keyword
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MAP = SCRIPTS / "renames" / "close_lanemodels.toml"
PACKAGES = ("evaluation", "models", "inference", "serving")
SHADOWS = set(dir(builtins)) | set(keyword.kwlist) | set(keyword.softkwlist)


class TestRenameCloseLanemodels:
    """The rename close lanemodels tests."""

    @staticmethod
    def structure():
        """Imports `scripts/structure.py`, which owns the naming rule."""
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        spec = importlib.util.spec_from_file_location(
            "structure", SCRIPTS / "structure.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def document():
        """The map, split into its entries and its review table."""
        found = tomllib.loads(MAP.read_text("utf-8"))
        review = found.pop("review", {})
        return found, review

    def test_every_new_name_is_one_word(self):
        rule = self.structure()
        entries = self.document()[0]
        bad = {
            old: new
            for old, new in entries.items()
            if not isinstance(new, str)
            or not new.isidentifier()
            or new.startswith("_")
            or rule.compound(new)
            or new in SHADOWS
        }
        assert not bad

    def test_every_old_name_is_compound_and_in_the_lane(self):
        rule = self.structure()
        entries, review = self.document()
        bad = [
            old
            for old in [*entries, *review]
            if old.split(".")[1] not in PACKAGES
            or not rule.compound(old.rpartition(".")[2])
            or old.rpartition(".")[2] in rule.EXEMPT
        ]
        assert not bad

    def test_kept_names_come_first_with_a_reason(self):
        entries, review = self.document()
        assert not set(entries) & set(review)
        assert all(
            candidates and candidates[0] == old.rpartition(".")[2]
            for old, candidates in review.items()
        )
        lines = MAP.read_text("utf-8").split("\n[review]\n", 1)[1].splitlines()
        kept = [line for line in lines if line.startswith('"')]
        assert len(kept) == len(review)
        assert all("  # " in line and line.split("  # ", 1)[1] for line in kept)

    def test_no_two_entries_share_a_new_name_in_one_scope(self):
        entries = self.document()[0]
        scopes = collections.Counter(
            (old.rpartition(".")[0], new) for old, new in entries.items()
        )
        assert not [scope for scope, count in scopes.items() if count > 1]
