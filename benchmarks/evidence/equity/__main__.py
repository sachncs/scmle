"""The C16 command line.

    python -m benchmarks.evidence.equity --smoke
    python -m benchmarks.evidence.equity --smoke --seeds 1 --rows D1 E1
    python -m benchmarks.evidence.equity --write
    python -m benchmarks.evidence.equity --write --validation

`--smoke` runs every row (or those named by `--rows`) at `--seeds` seeds
per arm (default 2) on the development stream `equity.development` and
prints the document; it writes nothing and decides nothing. `--write`
runs every row at the registered `seeds` and writes
`benchmarks/evidence/equity.json`; it draws the development stream unless
`--validation` is given, which only the registered run in Wave D does.
"""

import argparse
import json
import logging
import sys

from benchmarks.evidence.equity import design
from benchmarks.evidence.equity import runner
from benchmarks.evidence.planted import streams

logger = logging.getLogger(__name__)

# Seeds per arm of a smoke run: enough to see each arm run, deciding nothing.
SMOKE = 2


class Command:
    """Parses the arguments and runs C16."""

    def parser(self) -> argparse.ArgumentParser:
        """The command's arguments.

        Returns:
            The parser.
        """
        found = argparse.ArgumentParser(
            prog="python -m benchmarks.evidence.equity", description=__doc__
        )
        mode = found.add_mutually_exclusive_group(required=True)
        mode.add_argument(
            "--smoke", action="store_true", help="a few development seeds"
        )
        mode.add_argument(
            "--write", action="store_true", help="the full study, written"
        )
        found.add_argument(
            "--validation",
            action="store_true",
            help="draw equity.validation (registered run only, with --write)",
        )
        found.add_argument(
            "--seeds", type=int, default=SMOKE, help="smoke seeds per arm"
        )
        found.add_argument(
            "--rows", nargs="+", default=[], help="smoke rows (D1 ... M2)"
        )
        return found

    def main(self, arguments: list[str] | None = None) -> int:
        """Runs the command.

        Args:
            arguments: The command line, or None for `sys.argv`.

        Returns:
            The exit status: 0 on success, 2 for a refused combination.
        """
        options = self.parser().parse_args(arguments)
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s %(message)s"
        )
        if options.validation and not options.write:
            logger.error("--validation is for the registered --write run")
            return 2
        if options.write:
            stream = streams.Stream.development(runner.MODULE)
            if options.validation:
                stream = streams.Stream.validation(runner.MODULE)
            work = runner.Run(stream=stream, seeds=self.planned())
            document = work.execute()
            work.write(document)
        else:
            work = runner.Run(
                stream=streams.Stream.development(runner.MODULE),
                seeds=options.seeds,
                labels=tuple(options.rows),
            )
            document = work.execute()
        sys.stdout.write(json.dumps(document, indent=1) + "\n")
        return 0

    def planned(self) -> int:
        """The registered seeds per arm.

        Returns:
            `seeds` of `acceptance.toml`.
        """
        return design.Settings.load().seeds


if __name__ == "__main__":
    sys.exit(Command().main())
