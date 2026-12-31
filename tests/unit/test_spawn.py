"""Tests for the refusal of trials started from an unguarded script.

Trials start with `forkserver` or `spawn`, which re-import the main script
in each child; a script that starts training at module level would start it
again there, and the child dies while bootstrapping. The parent refuses
before any child starts, naming the guard idiom, and leaves every other
way of running (guarded scripts, `python -m` packages, `-c`, interactive
code, test runners) alone.
"""

import math
import subprocess  # nosec B404
import sys
import types

import pytest

from scmle.contracts import errors
from scmle.runtime import launcher
from scmle.runtime import limits

GUARD = 'if __name__ == "__main__":'
CALL = "limits.Supervisor().run(math.sqrt, 4.0)"
HEADER = "import math\nfrom scmle.runtime import limits\n"


GUARDS = [
    'if __name__ == "__main__" and True:\n    launcher.Launcher(context=multiprocessing.get_context("spawn")).guard()\n',
    'if __name__ != "__main__":\n    pass\nelse:\n    launcher.Launcher(context=multiprocessing.get_context("spawn")).guard()\n',
    'if __name__ in ("__main__",):\n    launcher.Launcher(context=multiprocessing.get_context("spawn")).guard()\n',
    'if "__main__" == __name__:\n    launcher.Launcher(context=multiprocessing.get_context("spawn")).guard()\n',
    'if not __name__ != "__main__":\n    launcher.Launcher(context=multiprocessing.get_context("spawn")).guard()\n',
]


class TestSpawn:
    """The spawn tests."""

    @staticmethod
    def launch(arguments, folder):
        return subprocess.run(  # nosec B603
            [sys.executable, *arguments],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def test_an_unguarded_script_is_refused_with_the_guard_named(
        self, tmp_path
    ):
        script = tmp_path / "unguarded.py"
        script.write_text(f"{HEADER}print('RESULT', {CALL})\n")
        done = self.launch([str(script)], tmp_path)
        assert done.returncode != 0
        last = done.stderr.strip().splitlines()[-1]
        assert last.startswith("scmle.contracts.errors.InputError")
        assert GUARD in last
        assert "trial process died" not in done.stderr
        assert "bootstrapping" not in done.stderr

    def test_an_unguarded_main_function_call_is_refused(self, tmp_path):
        script = tmp_path / "caller.py"
        script.write_text(
            f"{HEADER}\n\ndef main():\n    print('RESULT', {CALL})\n\n\nmain()\n"
        )
        done = self.launch([str(script)], tmp_path)
        assert done.returncode != 0
        assert GUARD in done.stderr.strip().splitlines()[-1]

    def test_a_guarded_script_runs(self, tmp_path):
        script = tmp_path / "guarded.py"
        script.write_text(f"{HEADER}{GUARD}\n    print('RESULT', {CALL})\n")
        done = self.launch([str(script)], tmp_path)
        assert done.returncode == 0, done.stderr
        assert "RESULT 2.0" in done.stdout

    def test_a_package_main_under_dash_m_runs(self, tmp_path):
        # multiprocessing never re-runs a package's __main__ (pytest's case).
        package = tmp_path / "tool"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "__main__.py").write_text(
            f"{HEADER}print('RESULT', {CALL})\n"
        )
        done = self.launch(["-m", "tool"], tmp_path)
        assert done.returncode == 0, done.stderr
        assert "RESULT 2.0" in done.stdout

    def test_dash_c_code_runs(self, tmp_path):
        done = self.launch(["-c", f"{HEADER}print('RESULT', {CALL})"], tmp_path)
        assert done.returncode == 0, done.stderr
        assert "RESULT 2.0" in done.stdout

    @staticmethod
    def run_as_main(monkeypatch, path, source, filename=None):
        """Executes `source` as the module body of a fake `__main__` at `path`."""
        module = types.ModuleType("__main__")
        module.__file__ = str(path)
        monkeypatch.setitem(sys.modules, "__main__", module)
        code = compile(source, filename or str(path), "exec")
        exec(code, vars(module))  # nosec B102 -- test code

    def test_guard_refuses_a_module_level_call(self, monkeypatch, tmp_path):
        path = tmp_path / "script.py"
        source = "import multiprocessing\nfrom scmle.runtime import launcher\nlauncher.Launcher(context=multiprocessing.get_context('forkserver')).guard()\n"
        path.write_text(source)
        with pytest.raises(errors.InputError, match="__name__"):
            self.run_as_main(monkeypatch, path, source)

    def test_guard_allows_a_call_inside_the_guard(self, monkeypatch, tmp_path):
        path = tmp_path / "script.py"
        source = (
            "import multiprocessing\nfrom scmle.runtime import launcher\n"
            f"{GUARD}\n"
            "    launcher.Launcher(context=multiprocessing.get_context('spawn')).guard()\n"
        )
        path.write_text(source)
        self.run_as_main(monkeypatch, path, source)

    def test_guard_allows_fork_and_interactive_input(
        self, monkeypatch, tmp_path
    ):
        path = tmp_path / "script.py"
        source = "import multiprocessing\nfrom scmle.runtime import launcher\nlauncher.Launcher(context=multiprocessing.get_context('fork')).guard()\n"
        path.write_text(source)
        self.run_as_main(monkeypatch, path, source)
        # Typed at a prompt after the script ran (`python -i`): not the file.
        typed = "import multiprocessing\nfrom scmle.runtime import launcher\nlauncher.Launcher(context=multiprocessing.get_context('spawn')).guard()\n"
        self.run_as_main(monkeypatch, path, typed, filename="<stdin>")

    def test_guard_allows_an_unreadable_script(self, monkeypatch, tmp_path):
        path = tmp_path / "gone.py"
        source = "import multiprocessing\nfrom scmle.runtime import launcher\nlauncher.Launcher(context=multiprocessing.get_context('spawn')).guard()\n"
        self.run_as_main(monkeypatch, path, source)

    def test_guard_allows_a_main_without_a_file(self, monkeypatch):
        module = types.ModuleType("__main__")
        monkeypatch.setitem(sys.modules, "__main__", module)
        exec(  # nosec B102 -- test code
            compile(
                "import multiprocessing\nfrom scmle.runtime import launcher\nlauncher.Launcher(context=multiprocessing.get_context('spawn')).guard()\n",
                "<input>",
                "exec",
            ),
            vars(module),
        )

    def test_prepare_checks_the_guard_under_pytest(self):
        # pytest's own __main__ is guarded or a package main: never refused.
        assert launcher.Launcher.prepare().context.get_start_method() in {
            "spawn",
            "forkserver",
        }
        assert limits.Supervisor().run(math.sqrt, 9.0) == 3.0

    def test_an_unguarded_training_script_names_the_guard(self, tmp_path):
        # The README example without its guard: refused before any trial.
        script = tmp_path / "train.py"
        script.write_text(
            "import sklearn.datasets\n"
            "import scmle.api.project\n"
            "table = sklearn.datasets.load_breast_cancer(as_frame=True).frame\n"
            "table.to_parquet('cancer.parquet')\n"
            "project = scmle.api.project.Project(\n"
            "    data='cancer.parquet', target='target', metric='roc_auc', budget=60\n"
            ")\n"
            "project.run()\n"
        )
        done = self.launch([str(script)], tmp_path)
        assert done.returncode != 0
        last = done.stderr.strip().splitlines()[-1]
        assert last.startswith("scmle.contracts.errors.InputError")
        assert GUARD in last
        assert "all trials failed" not in done.stderr

    @pytest.mark.parametrize("body", GUARDS)
    def test_guard_allows_every_spelling_of_the_guard(
        self, monkeypatch, tmp_path, body
    ):
        path = tmp_path / "script.py"
        source = f"import multiprocessing\nfrom scmle.runtime import launcher\n{body}"
        path.write_text(source)
        self.run_as_main(monkeypatch, path, source)

    def test_guard_refuses_a_call_under_an_unrelated_test(
        self, monkeypatch, tmp_path
    ):
        path = tmp_path / "script.py"
        source = (
            "import multiprocessing\nfrom scmle.runtime import launcher\n"
            "if True:\n"
            "    launcher.Launcher(context=multiprocessing.get_context('spawn')).guard()\n"
        )
        path.write_text(source)
        with pytest.raises(errors.InputError, match="__name__"):
            self.run_as_main(monkeypatch, path, source)

    def test_a_compound_guard_script_runs(self, tmp_path):
        script = tmp_path / "compound.py"
        script.write_text(
            f'{HEADER}if __name__ == "__main__" and True:\n'
            f"    print('RESULT', {CALL})\n"
        )
        done = self.launch([str(script)], tmp_path)
        assert done.returncode == 0, done.stderr
        assert "RESULT 2.0" in done.stdout
