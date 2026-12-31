"""The command line imports only the command modules a run needs.

`scmle serve` used to load every command module (2,524 modules and about
270 MiB resident) when serving needs only `scmle.cli.delivery` (about 1,930
modules and 231 MiB), which counted against the C7 400 MiB objective.
"""

import subprocess
import sys

from scmle import cli

# Every command module but `command`, which holds the base class.
MODULES = (
    "clustering",
    "delivery",
    "erasure",
    "governance",
    "intake",
    "rollout",
    "training",
)


class TestCliImports:
    """The cli imports tests."""

    @staticmethod
    def loaded(code: str) -> set[str]:
        """Runs code in a fresh interpreter and lists the command modules loaded.

        Args:
            code: Python statements to run after `import sys`.

        Returns:
            The names in `MODULES` whose `scmle.cli.<name>` module was loaded.
        """
        probe = (
            f"import sys\n{code}\n"
            f"print(' '.join(m for m in {MODULES!r} "
            "if 'scmle.cli.' + m in sys.modules))"
        )
        shown = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        # The last line: the code may print (help, for instance) before it.
        return set(shown.stdout.splitlines()[-1].split())

    def test_importing_the_package_loads_no_command_module(self):
        assert self.loaded("import scmle.cli") == set()

    def test_serve_loads_only_the_delivery_commands(self):
        code = (
            "import scmle.cli\n"
            "try:\n"
            "    scmle.cli.Registry.main(['serve', '--help'])\n"
            "except SystemExit:\n"
            "    pass\n"
        )
        assert self.loaded(code) == {"delivery"}

    def test_global_flags_before_the_command_still_select_it(self):
        code = (
            "import scmle.cli\n"
            "try:\n"
            "    scmle.cli.Registry.main(['--log-level', 'DEBUG', '--debug', 'serve', "
            "'--help'])\n"
            "except SystemExit:\n"
            "    pass\n"
        )
        assert self.loaded(code) == {"delivery"}

    def test_every_command_is_still_registered_in_order(self):
        names = [command.name for command in cli.Registry.commands()]
        assert names == [name for name, ignored, unused in cli.REGISTRY]
        assert len(set(names)) == len(names)
        choices = next(
            action.choices
            for action in vars(cli.Registry.build())["_actions"]
            if action.dest == "command"
        )
        assert list(choices) == names

    def test_select_reads_the_command_past_global_options(self):
        assert cli.Registry.select(["serve", "bundle"]) == "serve"
        assert (
            cli.Registry.select(["--log-level", "DEBUG", "run", "d.csv"])
            == "run"
        )
        assert (
            cli.Registry.select(["--log-level=DEBUG", "--trace", "run"])
            == "run"
        )
        assert cli.Registry.select(["--log-l", "serve", "plan"]) == "plan"

    def test_select_leaves_help_and_unknown_commands_to_the_full_parser(self):
        assert cli.Registry.select(["--help", "serve"]) is None
        assert cli.Registry.select(["-h"]) is None
        assert cli.Registry.select(["--he", "serve"]) is None
        assert cli.Registry.select(["serv"]) is None
        assert cli.Registry.select([]) is None
