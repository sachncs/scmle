"""The C18 command line: smoke, write and validation runs.

`--smoke` runs `smoke` seeds of every deciding study on the development
stream, without the dose curve, and prints the report; it writes nothing
and decides nothing. `--write` runs the registered `seeds` per arm with the
dose curve and writes `benchmarks/evidence/privacy.json`; it draws the
development stream unless `--validation` opens `privacy.validation`, which
only the registered run may do (docs/preregistration/c18.md, Split).
"""

import argparse
import hashlib
import json
import logging
import pathlib
from typing import ClassVar

from benchmarks import acceptance
from benchmarks.evidence.planted import streams
from benchmarks.evidence.privacy import studies

logger = logging.getLogger(__name__)


class Runner:
    """Parses the arguments, runs the claim and stores the result.

    Attributes:
        module: The stream's module name.
        smoke: Seeds per arm of a smoke run (enough to exercise every
            study and outcome path, well under a minute; decides nothing).
        root: The repository root.
        output: Where `--write` stores the report.
        sources: Folders whose Python files make up the `code` digest:
            this package, the generator and the probes under test.
    """

    module: ClassVar[str] = "privacy"
    smoke: ClassVar[int] = 2
    root: ClassVar[pathlib.Path] = pathlib.Path(__file__).resolve().parents[3]
    output: ClassVar[pathlib.Path] = root / "benchmarks/evidence/privacy.json"
    sources: ClassVar[tuple[str, ...]] = (
        "benchmarks/evidence/privacy",
        "benchmarks/evidence/planted",
        "scmle/evaluation/privacy",
        "scmle/evaluation/holistic",
    )

    def digest(self) -> str:
        """SHA-256 over the code that decides C18.

        Returns:
            The hex digest of every source file's relative path and bytes,
            in path order.
        """
        found = hashlib.sha256()
        files = sorted(
            path
            for folder in self.sources
            for path in (self.root / folder).glob("*.py")
        )
        for path in files:
            found.update(path.relative_to(self.root).as_posix().encode())
            found.update(path.read_bytes())
        return found.hexdigest()

    def stream(self, validation: bool) -> streams.Stream:
        """The stream a run draws.

        Args:
            validation: Whether this is the registered validation run.

        Returns:
            `privacy.validation` when asked, else `privacy.development`.
        """
        if validation:
            return streams.Stream(
                module=self.module, split=streams.Split.VALIDATION
            )
        return streams.Stream.development(self.module)

    def measure(
        self, seeds: int, validation: bool, curve: bool
    ) -> dict[str, object]:
        """Runs the claim and builds the stored document.

        Args:
            seeds: Seeds per arm.
            validation: Whether to draw the validation stream.
            curve: Whether to run the dose curve.

        Returns:
            The report with its `code` digest.
        """
        claim = studies.Claim(self.stream(validation), seeds)
        report = claim.run(curve=curve)
        logger.info(
            "C18 on %s, %d seeds per arm: passed %s",
            report.stream,
            seeds,
            report.passed,
        )
        return {"code": self.digest(), **report.encode()}

    def main(self, arguments: list[str] | None = None) -> int:
        """Runs a smoke or registered run.

        Args:
            arguments: Command-line arguments; `sys.argv` when None.

        Returns:
            0 when the run finished (whatever C18's verdict).
        """
        parser = argparse.ArgumentParser(description=__doc__)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--smoke", action="store_true")
        mode.add_argument("--write", action="store_true")
        parser.add_argument("--validation", action="store_true")
        parsed = parser.parse_args(arguments)
        if parsed.smoke and parsed.validation:
            parser.error("a smoke run never draws the validation stream")
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        if parsed.smoke:
            found = self.measure(self.smoke, validation=False, curve=False)
            print(json.dumps(found, indent=2))
            return 0
        seeds = int(acceptance.load()["seeds"].value)
        found = self.measure(seeds, validation=parsed.validation, curve=True)
        self.output.write_text(json.dumps(found, indent=2) + "\n", "utf-8")
        logger.info("wrote %s", self.output.relative_to(self.root))
        return 0
