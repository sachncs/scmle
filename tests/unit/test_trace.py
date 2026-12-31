"""A traced hash follows the code a result reaches, and only that (task 0.2).

Each test writes a small module that pretends to live in the package, so
`trace.Trace.digest` follows it, then edits one part and checks whether the hash moved.
"""

import ast
import importlib.util
import inspect
import os
import sys
import textwrap

import pytest

from scmle.assurance.detectors import trace

BASE = """
LIMIT = 3


def helper(x):
    return x + LIMIT


def entry(x):
    total = helper(x)
    return total


def elsewhere(x):
    return x * 100


def family(x):
    return x
"""


class TestTrace:
    """The trace tests."""

    @staticmethod
    def build(folder, source, name="scmle.tracedemo"):
        """Imports `source` as a package module and returns it."""
        path = folder / "tracedemo.py"
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    @pytest.fixture
    def traced(self, tmp_path):
        """Hash of `entry` for a version of the module."""
        count = iter(range(1000))

        def run(source):
            folder = tmp_path / str(next(count))
            folder.mkdir()
            module = self.build(folder, source)
            try:
                return trace.Trace().digest(module.entry)
            finally:
                sys.modules.pop("scmle.tracedemo", None)

        return run

    @staticmethod
    def reach(*entries):
        """Qualified names of the package code `trace.Trace.digest` follows from `entries`."""
        reached = set()
        queue = list(entries)
        while queue:
            item = queue.pop()
            name = f"{item.__module__}.{item.__qualname__}"
            if name in reached:
                continue
            reached.add(name)
            tree = ast.parse(textwrap.dedent(inspect.getsource(item)))
            scope = vars(inspect.getmodule(item))
            for dotted in trace.Trace.references(tree):
                for value in trace.Trace().resolve(scope, dotted):
                    target = inspect.unwrap(value) if callable(value) else value
                    if trace.Trace().owned(target):
                        queue.append(target)
                    elif not trace.Trace().steady(target):
                        queue.extend(trace.Trace().members(target))
        return reached

    def test_the_hash_is_stable(self, traced):
        assert traced(BASE) == traced(BASE)

    def test_editing_unreached_code_does_not_move_the_hash(self, traced):
        edited = BASE.replace("return x * 100", "return x * 200")
        assert traced(edited) == traced(BASE)

    def test_editing_a_reached_helper_moves_the_hash(self, traced):
        edited = BASE.replace("return x + LIMIT", "return x - LIMIT")
        assert traced(edited) != traced(BASE)

    def test_changing_a_constant_it_reads_moves_the_hash(self, traced):
        assert traced(BASE.replace("LIMIT = 3", "LIMIT = 4")) != traced(BASE)

    def test_comments_and_docstrings_do_not_move_the_hash(self, traced):
        edited = BASE.replace(
            "def helper(x):\n", 'def helper(x):\n    """Adds."""  # note\n'
        )
        assert traced(edited) == traced(BASE)

    def test_a_local_named_like_a_module_function_is_not_followed(self, traced):
        shadowing = BASE.replace(
            "    total = helper(x)\n    return total",
            "    family = helper(x)\n    return family",
        )
        edited = shadowing.replace(
            "def family(x):\n    return x", "def family(x):\n    return -x"
        )
        assert traced(edited) == traced(shadowing)

    def test_a_constant_entry_is_part_of_the_hash(self, tmp_path):
        module = self.build(tmp_path, BASE)
        try:
            one = trace.Trace().digest(module.entry, {"ceiling": 0.95})
            two = trace.Trace().digest(module.entry, {"ceiling": 0.90})
        finally:
            sys.modules.pop("scmle.tracedemo", None)
        assert one != two

    def test_a_mapping_of_live_objects_is_not_steady(self):
        # sys.modules once reached the screen certificate key this way: its text
        # changes with what a process has imported.
        tracer = trace.Trace()
        assert not tracer.steady({"os": os, "sys": sys})
        assert not tracer.steady({"dedent": textwrap.dedent})
        assert not tracer.steady({"kind": trace.Trace})
        assert not tracer.steady([1, textwrap.dedent])
        assert not tracer.steady((1, (2, object())))
        assert not tracer.steady(trace.Trace(constants=(int, type)))

    def test_a_plain_mapping_of_numbers_and_text_is_steady(self):
        tracer = trace.Trace()
        assert tracer.steady({"ceiling": 0.95, "name": "screen", "folds": 5})
        assert tracer.steady({"nested": {"a": [1, 2.5, ("x", None)]}})
        assert tracer.steady(frozenset({1, 2}))
        looped: list = [1]
        looped.append(looped)
        assert tracer.steady(looped)

    def test_editing_code_a_registry_dispatches_to_moves_the_hash(self, traced):
        registry = (
            BASE.replace("total = helper(x)", "total = KINDS['one'](x)")
            + "\n\nKINDS = {'one': elsewhere}\n"
        )
        edited = registry.replace("return x * 100", "return x * 200")
        assert traced(edited) != traced(registry)

    def test_a_mapping_of_modules_is_refused_as_an_entry(self):
        with pytest.raises(ValueError, match="package code or constants"):
            trace.Trace().digest({"sys": sys})

    def test_entries_outside_the_package_are_refused(self):
        with pytest.raises(ValueError, match="package code or constants"):
            trace.Trace().digest(textwrap.dedent)
        with pytest.raises(ValueError, match="package code or constants"):
            trace.Trace().digest()

    def test_the_screen_digest_reaches_the_procedure_and_not_its_wiring(self):
        from scmle.assurance.admissibility import plants
        from scmle.assurance.admissibility.screen import scanner

        reached = self.reach(scanner.Scanner, plants.Plants)
        package = "scmle.assurance.admissibility.screen"
        wiring = {
            f"{package}.vetting.Vetting",
            f"{package}.planning.Probe",
            f"{package}.planning.Certificates",
        }
        assert not set(reached) & wiring
        assert f"{package}.scanner.Scanner" in reached
        assert "scmle.assurance.admissibility.plants.Numbers" in reached
