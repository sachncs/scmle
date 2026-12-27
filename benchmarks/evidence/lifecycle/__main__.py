"""The C15 command line.

    python -m benchmarks.evidence.lifecycle --write
    python -m benchmarks.evidence.lifecycle --write --projects 20 --signals 4
    python -m benchmarks.evidence.lifecycle --write --secondaries 0
    python -m benchmarks.evidence.lifecycle --write --arms full plain single
    python -m benchmarks.evidence.lifecycle --summary

`--write` runs every arm on every project not yet in `lifecycle.jsonl`
(the run resumes after an interruption) and then writes
`lifecycle.json`. Without `--projects`, `--signals` and `--secondaries`
the registered counts (`lifecycle_projects`, `signal_projects`,
`secondary_projects`) are run. `--stream`
names the seed stream; the default is the development stream, whose runs
decide nothing.
"""

import argparse
import json
import logging
import sys

from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import runner
from benchmarks.evidence.lifecycle import settings

logger = logging.getLogger(__name__)


class Command:
    """Parses the arguments and runs or summarises C15."""

    def parser(self) -> argparse.ArgumentParser:
        """The command's arguments."""
        found = argparse.ArgumentParser(
            prog="python -m benchmarks.evidence.lifecycle", description=__doc__
        )
        found.add_argument(
            "--write", action="store_true", help="run and write lifecycle.json"
        )
        found.add_argument(
            "--projects", type=int, default=None, help="null projects"
        )
        found.add_argument(
            "--signals", type=int, default=None, help="signal projects"
        )
        found.add_argument(
            "--secondaries",
            type=int,
            default=None,
            help="secondary signal projects",
        )
        found.add_argument(
            "--arms",
            nargs="+",
            choices=settings.ARMS,
            default=list(settings.ARMS),
        )
        found.add_argument(
            "--stream", default=settings.STREAM, help="seed stream"
        )
        found.add_argument(
            "--summary", action="store_true", help="print the stored verdict"
        )
        return found

    def main(self, arguments: list[str] | None = None) -> int:
        """Runs the command.

        Args:
            arguments: The command line, or None for `sys.argv`.

        Returns:
            The exit status: 0 on success, 2 when nothing was asked.
        """
        options = self.parser().parse_args(arguments)
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s %(message)s"
        )
        config = settings.Settings.load()
        if options.write:
            count = (
                config.projects
                if options.projects is None
                else options.projects
            )
            signals = (
                config.signals if options.signals is None else options.signals
            )
            secondaries = (
                config.secondaries
                if options.secondaries is None
                else options.secondaries
            )
            catalog = projects.Catalog(config, options.stream)
            chosen = catalog.build(count, signals, secondaries)
            names = tuple(options.arms)
            work = runner.Runner(config, options.stream)
            work.run(chosen, names)
            document = work.write(chosen, names, catalog.exclusions)
            sys.stdout.write(json.dumps(document["verdict"], indent=1) + "\n")
            return 0
        if options.summary:
            document = json.loads(runner.DOCUMENT.read_text(encoding="utf-8"))
            sys.stdout.write(json.dumps(document["verdict"], indent=1) + "\n")
            return 0
        self.parser().print_usage()
        return 2


if __name__ == "__main__":
    sys.exit(Command().main())
