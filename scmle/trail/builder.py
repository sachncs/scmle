"""Builds a trail folder from the records of one deployed model."""

from collections.abc import Mapping
import dataclasses
import logging
from pathlib import Path
import shutil

from scmle.trail import chain
from scmle.trail import records

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Builder:
    """The record folders of one deployed model a trail is built from.

    Attributes:
        run: The charter run directory.
        framing: The ``scmle frame`` output directory.
        registry: The local registry root.
        deployment: The loop's deployment directory, which also holds
            ``observed_outcomes.json``.
        inputs: The signed ``inputs.json``; it must exist.
    """

    run: Path
    framing: Path
    registry: Path
    deployment: Path
    inputs: Path

    @staticmethod
    def collect(source: Path, target: Path, names: tuple[str, ...]) -> None:
        """Copies the named files that exist, keeping their relative paths.

        Args:
            source: Directory the files are read from.
            target: Directory the files are copied into; subdirectories are
                created as needed.
            names: Paths relative to `source`; those that are not files are
                skipped.
        """
        for name in names:
            found = source / name
            if found.is_file():
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found, destination)

    def build(
        self, output: str | Path, keys: Mapping[str, str | bytes | None]
    ) -> chain.Verification:
        """Copies the retained records and `inputs.json`, and seals the trail.

        Only the files named in `records` that exist are copied; missing ones
        are skipped, and the trial files are taken from `run/trials`.

        Args:
            output: Trail folder to write (created if absent).
            keys: Keys by role (``analyst`` signs the trail; the others are
                used to check the signed sections of `inputs.json`).

        Returns:
            The verification of the trail just written.
        """
        folder = Path(output)
        base = folder / records.RETAINED
        self.collect(self.run, base / "run", records.RUN_FILES)
        for trial in sorted((self.run / "trials").glob("trial_*.json")):
            self.collect(self.run, base / "run", (f"trials/{trial.name}",))
        self.collect(self.framing, base / "framing", records.FRAMING_FILES)
        self.collect(self.registry, base / "registry", records.REGISTRY_FILES)
        self.collect(
            self.deployment, base / "deployment", records.DEPLOYMENT_FILES
        )
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.inputs, folder / records.INPUTS)
        logger.info("copied the retained records into a trail folder")
        return chain.Chain(folder, keys).seal()
