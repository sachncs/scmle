"""Certificate stores shipped with the package, and how gates read them.

Each store is a JSON file written by the qualification harness
(`python -m benchmarks.qualification`) and read by the gate it certifies.
The stores live inside the package, so an installed wheel gates exactly as
a source checkout does: a gate never turns descriptive because the harness
folder is absent (ERR-1).

Two layouts exist. A detector store (`certificates.Store`) holds one
certificate per detector, keyed by the hash of the detector's code
(`Shelf.review` reads it). A gate store holds, under `gates`, one
measurement per gate key with `passed` and a `method_hash` over the package
functions the gate rests on (`Shelf.examine` reads it); its `code_hash`
also covers harness code the package cannot hash, so only `method_hash` can
tell an installed copy whether the certificate is current.

Either reader returns a `Warrant`. It is `gating` only when every required
certificate is on file, was measured on the current code and passed its
pre-registered floor; a missing file, a missing entry, a stale hash or a
missed floor makes it `descriptive`, and the gate must then refuse the
action the certificate would have licensed, saying why.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import importlib.resources
import json
import logging
import pathlib
import typing

from scmle.assurance.detectors import certificates
from scmle.contracts import errors

logger = logging.getLogger(__name__)

DIRECTORY = pathlib.Path(str(importlib.resources.files(__name__)))


class Entry(typing.TypedDict, total=False):
    """One gate's measurement in a gate store.

    Attributes:
        passed: Whether the gate met its pre-registered floor.
        method_hash: Hash of the package functions the gate measured.
    """

    passed: bool
    method_hash: str


class Document(typing.TypedDict, total=False):
    """A gate store as the harness writes it.

    Attributes:
        gates: Gate key to its measurement.
        charter_inputs: Setting name to the value the gates were measured
            under.
    """

    gates: dict[str, Entry]
    charter_inputs: dict[str, float]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Warrant:
    """Whether a gate's certificate lets it act, and why.

    Attributes:
        status: `gating` when every required certificate is current and
            passed, otherwise `descriptive`.
        reason: One sentence naming the store and what was found.
    """

    status: certificates.Authority
    reason: str

    @property
    def gating(self) -> bool:
        """Whether the gate may act on its certified result."""
        return self.status is certificates.Authority.GATING

    @classmethod
    def descriptive(cls, reason: str) -> "Warrant":
        """Builds a warrant that refuses the certified action.

        Args:
            reason: Why the certificate cannot be used.

        Returns:
            A `descriptive` warrant.
        """
        logger.info("certificate refuses its action: %s", reason)
        return cls(status=certificates.Authority.DESCRIPTIVE, reason=reason)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shelf:
    """One certificate store file and the gate checks that read it.

    Attributes:
        name: File name of the store.
        directory: Folder holding it, or None for the shipped stores, read
            from `DIRECTORY` at call time.
    """

    name: str
    directory: pathlib.Path | None = None

    @property
    def path(self) -> pathlib.Path:
        """The path of the store, read from `DIRECTORY` at call time."""
        return (DIRECTORY if self.directory is None else self.directory) / (
            self.name
        )

    def read(self) -> Document:
        """Reads the store as a JSON object.

        Returns:
            The document.

        Raises:
            InputError: If the file is not JSON or not an object.
        """
        path = self.path
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            logger.debug("certificate store %s is not JSON", path.name)
            raise errors.InputError(
                f"{path.name} is not JSON: {error}"
            ) from error
        if not isinstance(document, dict):
            logger.debug("certificate store %s is not an object", path.name)
            raise errors.InputError(f"{path.name} is not a JSON object")
        return typing.cast("Document", document)

    def inputs(self) -> dict[str, float]:
        """The charter inputs the store was measured under.

        Returns:
            The numeric entries of the `charter_inputs` object, empty when
            the store has none or the file is missing. A non-numeric entry
            is left out, so a gate comparing it finds no match and refuses.
        """
        if not self.path.is_file():
            return {}
        found = self.read().get("charter_inputs")
        if not isinstance(found, dict):
            return {}
        return {
            key: float(value)
            for key, value in found.items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        }

    def examine(self, gates: Mapping[str, str]) -> Warrant:
        """Reads the store as a gate store and checks the named gates.

        Args:
            gates: Gate key to the current hash of the package functions the
                gate rests on.

        Returns:
            `gating` when the file exists and every key has an entry whose
            `method_hash` equals the given hash and which passed; otherwise
            a `descriptive` warrant whose reason names the first problem.

        Raises:
            InputError: If the file is not a JSON object with a `gates`
                object.
        """
        name, path = self.name, self.path
        if not path.is_file():
            return Warrant.descriptive(f"{name} not found at {path}")
        entries = self.read().get("gates")
        if not isinstance(entries, dict):
            logger.debug("certificate store %s has no gates object", name)
            raise errors.InputError(f"{name} has no gates object")
        for key, current in gates.items():
            entry = entries.get(key)
            if not isinstance(entry, dict):
                return Warrant.descriptive(
                    f"{name} has no certificate for gate {key}"
                )
            if "method_hash" not in entry:
                return Warrant.descriptive(
                    f"{name} gate {key} is stale: it records no method hash "
                    "of the package code it measured"
                )
            if entry["method_hash"] != current:
                return Warrant.descriptive(
                    f"{name} gate {key} is stale: the code changed since it "
                    "was measured"
                )
            if entry.get("passed") is not True:
                return Warrant.descriptive(
                    f"{name} gate {key} missed its pre-registered floor"
                )
        logger.info("certificate store %s gates its action", name)
        return Warrant(
            status=certificates.Authority.GATING,
            reason=f"{name} gates {', '.join(gates)} passed on the current "
            "code",
        )

    def review(
        self, detectors: Mapping[str, tuple[str, Sequence[str]]]
    ) -> Warrant:
        """Reads the store as a detector store and checks the detectors.

        Args:
            detectors: Detector id to its current code hash and the defect
                types it must be certified for.

        Returns:
            `gating` when the store loads and every detector has a current
            certificate that passed for every listed defect type; otherwise
            a `descriptive` warrant whose reason names the first problem.
        """
        name, path = self.name, self.path
        if not path.is_file():
            return Warrant.descriptive(f"{name} not found at {path}")
        try:
            store = certificates.Store.load(path)
        except (
            certificates.CertificateError,
            errors.InputError,
            json.JSONDecodeError,
            KeyError,
            OSError,
        ) as error:
            # handled: an unreadable store makes the gate descriptive, and
            # the reason names the error
            return Warrant.descriptive(f"{name} is unreadable ({error})")
        for detector, (digest, defects) in detectors.items():
            state = store.state(detector, digest)
            if state is not certificates.Freshness.CURRENT:
                return Warrant.descriptive(
                    f"{name} certificate for {detector} is {state}"
                )
            for defect in defects:
                if store.status(detector, digest, defect) is not (
                    certificates.Authority.GATING
                ):
                    return Warrant.descriptive(
                        f"{name} certificate for {detector} did not pass "
                        f"for {defect}"
                    )
        logger.info("certificate store %s gates its action", name)
        return Warrant(
            status=certificates.Authority.GATING,
            reason=f"{name} certificates for {', '.join(detectors)} are "
            "current and passed",
        )
