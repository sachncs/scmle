"""The C17 command line (see the package docstring)."""

import argparse
import json
import logging
import sys

from benchmarks import acceptance
from benchmarks.evidence.attacks import studies
from benchmarks.evidence.planted import streams

logger = logging.getLogger(__name__)


class Command:
    """Parses the arguments and runs C17."""

    def parser(self) -> argparse.ArgumentParser:
        """The command's arguments.

        Returns:
            The parser.
        """
        found = argparse.ArgumentParser(
            prog="python -m benchmarks.evidence.attacks",
            description="C17 attack and corruption probes on planted defects.",
        )
        found.add_argument(
            "--smoke", action="store_true", help="two seeds, print only"
        )
        found.add_argument(
            "--write", action="store_true", help="the registered run"
        )
        found.add_argument(
            "--validation",
            action="store_true",
            help="draw the validation stream (registered run only)",
        )
        found.add_argument(
            "--studies", nargs="*", default=[], help="studies to run"
        )
        return found

    def main(self, arguments: list[str] | None = None) -> int:
        """Runs the command.

        Args:
            arguments: The command line, or None for `sys.argv`.

        Returns:
            0 on success, 2 when the options are wrong or nothing was
            asked.
        """
        options = self.parser().parse_args(arguments)
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s %(message)s"
        )
        if options.smoke == options.write:
            logger.error("choose one of --smoke and --write")
            return 2
        if options.validation and not options.write:
            logger.error("--validation is for the registered --write run")
            return 2
        split = streams.Split.DEVELOPMENT
        if options.validation:
            split = streams.Split.VALIDATION
        seeds = studies.SMOKE
        if options.write:
            seeds = int(acceptance.load()["seeds"].value)
        report = studies.Evidence().run(
            split, seeds, tuple(options.studies), smoke=options.smoke
        )
        text = json.dumps(report.encode(), indent=2, sort_keys=False)
        if options.write:
            studies.OUTPUT.write_text(text + "\n", encoding="utf-8")
            logger.info("wrote %s", studies.OUTPUT.name)
        print(text)
        return 0


if __name__ == "__main__":
    sys.exit(Command().main())
