"""The C20 command line.

    python -m benchmarks.evidence.holistic --smoke
    python -m benchmarks.evidence.holistic --write
    python -m benchmarks.evidence.holistic --write --validation

`--smoke` runs a few projects of each part on the development stream and
prints the summary; it writes nothing and decides nothing. `--write` runs
the registered size (`seeds` projects in each part) and writes
`benchmarks/evidence/holistic.json`; it is the long measurement scheduled
for Wave D. `--validation` draws the validation stream
`holistic.validation`, for the registered run only (c20.md, Split).
"""

import argparse
import json
import logging
import sys
from typing import ClassVar

from benchmarks import acceptance
from benchmarks.evidence.holistic import study
from benchmarks.evidence.planted import streams

logger = logging.getLogger(__name__)


class Command:
    """Parses the arguments and runs C20.

    Attributes:
        module: The stream's module name.
        smoke: Part A and Part B projects of a smoke run.
    """

    module: ClassVar[str] = "holistic"
    smoke: ClassVar[tuple[int, int]] = (4, 1)

    def parser(self) -> argparse.ArgumentParser:
        """The command's arguments.

        Returns:
            The parser.
        """
        found = argparse.ArgumentParser(
            prog="python -m benchmarks.evidence.holistic", description=__doc__
        )
        mode = found.add_mutually_exclusive_group(required=True)
        mode.add_argument(
            "--smoke", action="store_true", help="a few development projects"
        )
        mode.add_argument(
            "--write", action="store_true", help="the registered run"
        )
        found.add_argument(
            "--validation",
            action="store_true",
            help="draw the validation stream (registered run only)",
        )
        return found

    def main(self, arguments: list[str] | None = None) -> int:
        """Runs the command.

        Args:
            arguments: The command line, or None for `sys.argv`.

        Returns:
            0 when every deciding row passed, else 1.
        """
        options = self.parser().parse_args(arguments)
        logging.basicConfig(
            level=logging.WARNING, format="%(levelname)s %(message)s"
        )
        variables = acceptance.load()
        stream = (
            streams.Stream.validation(self.module)
            if options.validation
            else streams.Stream.development(self.module)
        )
        projects, runs = self.smoke
        if options.write:
            projects = runs = int(variables["seeds"].value)
        work = study.Study(
            stream=stream, projects=projects, runs=runs, variables=variables
        )
        document = work.run()
        if options.write:
            study.Archive().write(document)
        summary = {
            key: document[key]
            for key in ("stream", "decides", "graded", "passed", "failed")
        }
        summary["reported"] = document["reported"]
        summary["passing"] = [row["row"] for row in document["passing"]]
        sys.stdout.write(json.dumps(summary, indent=1) + "\n")
        return 0 if document["passed"] else 1


if __name__ == "__main__":
    sys.exit(Command().main())
