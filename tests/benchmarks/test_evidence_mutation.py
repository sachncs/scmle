"""Claim C10 evidence: the mutation score of a pre-registered sample."""

import json

from benchmarks import acceptance
from benchmarks.evidence import mutation

CRASH = (
    "Traceback (most recent call last):\n"
    '  File "/x/site-packages/mutmut/__main__.py", line 1007, in drain\n'
    "    result = runner.wait_for_result()\n"
    '  File "/x/site-packages/mutmut/workers/isolation.py", line 889, in '
    "wait_for_result\n"
    "    worker = self._running.pop(pid)\n"
    "KeyError: 20420\n"
)


class TestEvidenceMutation:
    """The evidence mutation tests."""

    @staticmethod
    def module(name: str, killed: int, decided: int) -> dict:
        counts = dict.fromkeys(mutation.STATUSES, 0)
        counts["killed"] = killed
        counts["survived"] = decided - killed
        return {
            "module": name,
            "tests": [],
            "counts": counts,
            "decided": decided,
            "not_run": 0,
            "files": mutation.fingerprint([name]),
        }

    @staticmethod
    def document(modules: list[dict] | None = None) -> dict:
        """A current document; by default every planned mutant killed."""
        least, planned = mutation.required()
        each = -(-planned // least)
        names = mutation.population()[:least]
        modules = modules or [
            TestEvidenceMutation.module(n, each, each) for n in names
        ]
        return {
            "floor": acceptance.load()[mutation.VARIABLE].value,
            "code": mutation.digest(),
            "modules": modules,
        }

    def test_the_design_comes_from_the_floor_rule(self):
        least, planned = mutation.required()
        assert least == 19
        assert planned == 281
        assert mutation.design() == (19, 2 * 15)

    def test_the_draw_is_stratified_seeded_and_stable(self):
        paths = mutation.population()
        sample = mutation.draw(paths, 19)
        assert sample == mutation.draw(paths, 19)
        assert len(set(sample)) == 19
        assert len({mutation.stratum(p) for p in sample}) > 1

    def test_the_frame_keeps_untested_modules_and_drops_the_rest(
        self, tmp_path
    ):
        package = tmp_path / "scmle" / "part"
        package.mkdir(parents=True)
        (tmp_path / "tests" / "unit").mkdir(parents=True)
        body = "def f(x):\n    return x + 1\n"
        (package / "__init__.py").write_text("from scmle.part.used import f\n")
        (package / "__main__.py").write_text(body)
        (package / "used.py").write_text(body)
        (package / "lonely.py").write_text(body)
        (package / "flat.py").write_text("X = 1\n")
        (tmp_path / "tests" / "unit" / "test_used.py").write_text(
            "from scmle.part import used\nimport scmle.part.flat\n"
        )
        paths = mutation.population(tmp_path)
        kept, dropped = mutation.frame(paths, tmp_path)
        assert kept == ["scmle/part/lonely.py", "scmle/part/used.py"]
        assert dropped == {
            "entry point": ["scmle/part/__main__.py"],
            "no mutants": ["scmle/part/__init__.py", "scmle/part/flat.py"],
        }
        assert mutation.suite("scmle/part/lonely.py", tmp_path) == []

    def test_every_drawn_mutant_of_an_untested_module_is_a_survivor(
        self, tmp_path
    ):
        package = tmp_path / "scmle" / "part"
        package.mkdir(parents=True)
        (tmp_path / "tests" / "unit").mkdir(parents=True)
        (package / "lonely.py").write_text(
            "def f(x):\n    return x + 1\n", encoding="utf-8"
        )
        found = mutation.examine(tmp_path, "scmle/part/lonely.py", 0, 60.0)
        assert found["tests"] == []
        assert found["counts"]["killed"] == 0
        assert found["counts"]["no tests"] == found["decided"] > 0

    def test_a_package_init_takes_the_package_name(self):
        assert (
            mutation.dotted("scmle/pipeline/stages/__init__.py")
            == "scmle.pipeline.stages"
        )
        assert mutation.dotted("scmle/cli.py") == "scmle.cli"

    def test_allocation_is_proportional_by_largest_remainder(self):
        taken = mutation.allocate({"a": 6, "b": 3, "c": 1}, 5)
        assert taken == {"a": 3, "b": 2, "c": 0}
        assert sum(mutation.allocate({"a": 1, "b": 1}, 1).values()) == 1

    def test_strata_are_top_level_packages(self):
        assert (
            mutation.stratum("scmle/assurance/ledger/budget.py") == "assurance"
        )
        assert mutation.stratum("scmle/cli.py") == "root"

    def test_imports_see_both_forms(self):
        source = "import scmle.a.b\nfrom scmle.c import d\nfrom . import e\n"
        found = mutation.imports(source)
        assert {"scmle.a.b", "scmle.c", "scmle.c.d"} <= found
        assert "e" not in found

    def test_the_mutant_draw_is_seeded_and_capped(self):
        names = [f"m{i}" for i in range(100)]
        assert mutation.pick(names, 3, 10) == mutation.pick(names, 3, 10)
        assert len(mutation.pick(names, 3, 10)) == 10
        assert mutation.pick(names[:4], 0, 10) == sorted(names[:4])

    def test_only_a_test_failure_is_a_kill(self):
        assert mutation.classify(1) == "killed"
        assert mutation.classify(0) == "survived"
        assert mutation.classify(33) == "no tests"
        assert mutation.classify(36) == "timeout"
        assert mutation.classify(-11) == "crash"
        assert mutation.classify(None) is None

    def test_a_current_document_with_every_mutant_killed_passes(self):
        assert mutation.problems(self.document()) == []
        text, verdict = mutation.summary(self.document())
        assert verdict == "pass"
        assert "lower bound" in text

    def test_a_low_score_fails(self):
        least, planned = mutation.required()
        each = -(-planned // least)
        names = mutation.population()[:least]
        low = self.document(
            [self.module(n, each * 3 // 4, each) for n in names]
        )
        assert mutation.problems(low) == []
        assert mutation.summary(low)[1] == "fail"

    def test_too_few_modules_or_mutants_is_not_measured(self):
        names = mutation.population()[:18]
        few = self.document([self.module(n, 30, 30) for n in names])
        issues = mutation.problems(few)
        assert any("none can pass below 19" in i for i in issues)
        assert mutation.summary(few)[1] == "not measured"
        names = mutation.population()[:19]
        thin = self.document([self.module(n, 10, 10) for n in names])
        assert any("planned" in i for i in mutation.problems(thin))

    def test_changed_files_code_or_floor_are_not_measured(self):
        changed = self.document()
        changed["modules"][0] = changed["modules"][0] | {"files": "0" * 64}
        assert any("changed since run" in i for i in mutation.problems(changed))
        stale = self.document() | {"code": "0" * 64}
        assert "mutation: measured with other code" in mutation.problems(stale)
        moved = self.document() | {"floor": 0.5}
        assert any("floor" in i for i in mutation.problems(moved))

    def test_nothing_stored_is_not_measured(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mutation, "PATH", tmp_path / "mutation.json")
        assert mutation.summary() == ("no measurement", "not measured")
        assert mutation.problems() == ["mutation.json is missing"]
        assert mutation.main(["--check"]) == 1

    def test_check_reads_the_stored_document(
        self, tmp_path, monkeypatch, capsys
    ):
        path = tmp_path / "mutation.json"
        path.write_text(json.dumps(self.document()), encoding="utf-8")
        monkeypatch.setattr(mutation, "PATH", path)
        assert mutation.main(["--check"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

    def test_a_kill_set_that_reaches_nothing_counts_as_no_tests(self):
        assert mutation.idle(
            "Stopping early, because we could not find any "
            "test case for any mutant."
        )
        skipped = "7 skipped in 0.02s\nFAILED: Unable to force test failures"
        assert mutation.idle(skipped)
        broken = "1 failed, 7 skipped in 0.02s\nUnable to force test failures"
        assert not mutation.idle(broken)

    def test_a_tool_exception_is_told_apart_from_a_test_outcome(self):
        assert mutation.fault(1, CRASH) == "KeyError: 20420"
        assert mutation.fault(0, CRASH) is None
        assert mutation.fault(-1, CRASH) is None
        failing = (
            'File "/repo/tests/unit/test_a.py", line 3, in test_a\n'
            "AssertionError: 1 != 2\n"
        )
        assert mutation.fault(1, failing) is None
        assert mutation.fault(1, "mutmut exited without a traceback") is None

    def test_a_crash_in_the_worker_pool_is_recognised(self):
        assert mutation.pooled(CRASH)
        assert not mutation.pooled(CRASH.replace("workers/isolation", "core"))

    def test_the_retry_count_comes_from_alpha(self):
        alpha = acceptance.load()["alpha"].value
        assert mutation.attempts() == 5
        assert mutation.FLAKE ** mutation.attempts() <= alpha
        assert mutation.FLAKE ** (mutation.attempts() - 1) > alpha

    @staticmethod
    def fake(tmp_path, monkeypatch, crashes: int) -> list[list[str]]:
        """A tested module whose mutmut run crashes `crashes` times first."""
        package = tmp_path / "scmle" / "part"
        package.mkdir(parents=True)
        (tmp_path / "tests" / "unit").mkdir(parents=True)
        (package / "used.py").write_text("def f(x):\n    return x + 1\n")
        (tmp_path / "tests" / "unit" / "test_used.py").write_text(
            "from scmle.part import used\n"
        )
        path = "scmle/part/used.py"
        meta = tmp_path / "mutants" / f"{path}.meta"
        names = [f"scmle.part.used.x_f__mutmut_{i}" for i in range(1, 4)]
        calls: list[list[str]] = []

        def call(work, command, limit):
            calls.append(command)
            meta.parent.mkdir(parents=True, exist_ok=True)
            if command[0] == "-c":
                stored = dict.fromkeys(names)
            elif len([c for c in calls if c[0] == "-m"]) <= crashes:
                stored = {names[0]: 1, names[1]: None, names[2]: None}
                meta.write_text(json.dumps({"exit_code_by_key": stored}))
                return 1, CRASH
            else:
                stored = {names[0]: 1, names[1]: 1, names[2]: 0}
            meta.write_text(json.dumps({"exit_code_by_key": stored}))
            return 0, "done"

        monkeypatch.setattr(mutation, "call", call)
        return calls

    @staticmethod
    def runs(calls: list[list[str]]) -> list[list[str]]:
        return [c for c in calls if c[0] == "-m"]

    def test_a_crashed_module_is_retried_single_worker_and_noted(
        self, tmp_path, monkeypatch
    ):
        calls = self.fake(tmp_path, monkeypatch, crashes=2)
        found = mutation.examine(tmp_path, "scmle/part/used.py", 0, 60.0)
        made = self.runs(calls)
        assert len(made) == 3
        assert made[0][made[0].index("--max-children") + 1] == "2"
        assert all(c[c.index("--max-children") + 1] == "1" for c in made[1:])
        assert found["counts"]["killed"] == 2
        assert found["counts"]["survived"] == 1
        assert found["decided"] == 3
        assert not found["undecided"]
        assert len(found["retries"]) == 2
        assert all(
            r["exception"] == "KeyError: 20420" for r in found["retries"]
        )
        assert found["note"].count("KeyError: 20420") == 2

    def test_a_module_that_always_crashes_stays_undecided(
        self, tmp_path, monkeypatch
    ):
        calls = self.fake(tmp_path, monkeypatch, crashes=100)
        found = mutation.examine(tmp_path, "scmle/part/used.py", 0, 60.0)
        assert len(self.runs(calls)) == mutation.attempts()
        assert found["undecided"]
        assert found["decided"] == 0
        assert found["counts"]["killed"] == 0
        assert found["not_run"] == len(found["drawn"]) == 3
        assert len(found["retries"]) == mutation.attempts()
        assert found["note"].count("KeyError: 20420") == mutation.attempts()

    def test_an_undecided_module_keeps_the_row_not_measured(self):
        least, planned = mutation.required()
        each = -(-planned // least)
        names = mutation.population()[: least + 1]
        modules = [self.module(n, each, each) for n in names]
        modules[-1] = self.module(names[-1], 0, 0) | {
            "undecided": True,
            "note": "mutmut crashed",
        }
        found = self.document(modules)
        issues = mutation.problems(found)
        assert any("undecided" in i and names[-1] in i for i in issues)
        assert mutation.summary(found)[1] == "not measured"

    def test_a_deliberate_mutmut_exit_is_not_a_tool_crash(self):
        printed = CRASH.rsplit("KeyError", 1)[0] + "FAILED: Unable to force\n"
        assert mutation.fault(1, printed) is None
        assert mutation.fault(1, "Failed to run clean test\n") is None
