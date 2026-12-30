"""Signed provenance for a service folder and for the image built from it.

Two statements, in the shape of an in-toto statement (subject, predicate):

* `provenance.json`, written when the folder is packaged and shipped inside
  the image. Its subject is the model bundle (by manifest digest); its
  materials are the files that define the build. The service verifies it
  before it deserializes anything.
* `image-attestation.json`, written after the image is built, outside the
  image. Its subject is the image digest; it binds that digest to the
  provenance file and to the pinned base image.

Both are signed with HMAC-SHA256 under the signing key. That proves the
statement was made by a holder of the key and was not altered; it is not a
public-key signature, a transparency-log entry or a SLSA level, and it does
not prove that the build host was honest. Federated, keyless signing is not
provided.
"""

import argparse
from collections.abc import Mapping
import dataclasses
import hmac
import json
import logging
import pathlib
import sys
from typing import Any
from typing import TypedDict

from scmle.contracts import errors
from scmle.contracts import signing
from scmle.deploy import provenance

logger = logging.getLogger(__name__)

STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
SERVICE_PREDICATE = "https://scmle.dev/attestation/service-provenance/v1"
IMAGE_PREDICATE = "https://scmle.dev/attestation/image-binding/v1"
PROVENANCE_FILE = "provenance.json"
IMAGE_ATTESTATION_FILE = "image-attestation.json"
MATERIAL_FILES = (
    "Dockerfile",
    "serve.py",
    "requirements.txt",
    "requirements.lock",
    "environment.lock",
    "sbom.cdx.json",
)


class Envelope(TypedDict):
    """A statement wrapped with its signature.

    Attributes:
        statement: The signed statement.
        algorithm: The signature algorithm.
        signature: The signature, or None when no key could be resolved.
    """

    statement: Mapping[str, Any]
    algorithm: str
    signature: str | None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Statement:
    """An unsigned in-toto style statement about one subject.

    Attributes:
        body: The statement: its type, subject, predicate type and predicate.
    """

    body: dict[str, Any]

    @classmethod
    def make(
        cls,
        name: str,
        digest: str,
        kind: str,
        predicate: Mapping[str, Any],
    ) -> "Statement":
        """Builds an unsigned statement about one subject.

        Args:
            name: Name of the subject.
            digest: SHA-256 digest of the subject, with or without the
                `sha256:` prefix.
            kind: URI of the predicate type.
            predicate: Predicate content; copied.

        Returns:
            An in-toto style statement with one subject.
        """
        return cls(
            body={
                "_type": STATEMENT_TYPE,
                "subject": [
                    {
                        "name": name,
                        "digest": {"sha256": digest.removeprefix("sha256:")},
                    }
                ],
                "predicateType": kind,
                "predicate": dict(predicate),
            }
        )

    def envelope(self, key: str | bytes | None) -> Envelope:
        """Wraps the statement with its signature; unsigned without a key.

        Args:
            key: Signing key, or None to resolve it from the environment.

        Returns:
            A dict with the `statement`, the signature `algorithm` and the
            `signature`, which is None when no key could be resolved.
        """
        resolved = signing.Signer.keying(key)
        return {
            "statement": dict(self.body),
            "algorithm": signing.SIGNATURE_ALGORITHM,
            "signature": (
                None
                if resolved is None
                else signing.Signer(key=resolved).mac(self.body)
            ),
        }

    @classmethod
    def authenticate(
        cls, document: Mapping[str, Any], key: str | bytes | None
    ) -> tuple["Statement", bool]:
        """Checks a signed statement.

        Args:
            document: A document produced by `envelope`.
            key: Signing key, or None to resolve it from the environment.

        Returns:
            The statement and whether its signature was verified. A statement
            without a signature, or checked without a key, is returned as
            unverified; the caller decides whether that is acceptable.

        Raises:
            ArtifactError: If the document is malformed or its signature is
                present and wrong.
        """
        body = document.get("statement")
        if (
            not isinstance(body, dict)
            or body.get("_type") != STATEMENT_TYPE
            or not body.get("subject")
        ):
            logger.debug("refused an attestation that is not a statement")
            raise errors.ArtifactError("attestation is not a valid statement")
        if document.get("algorithm") != signing.SIGNATURE_ALGORITHM:
            logger.debug("refused an unsupported attestation algorithm")
            raise errors.ArtifactError("unsupported attestation algorithm")
        recorded = document.get("signature")
        resolved = signing.Signer.keying(key)
        if recorded is None or resolved is None:
            return cls(body=body), False
        expected = signing.Signer(key=resolved).mac(body)
        if not isinstance(recorded, str) or not hmac.compare_digest(
            recorded, expected
        ):
            logger.debug("refused an attestation whose signature is invalid")
            raise errors.ArtifactError(
                "attestation signature is invalid: the statement was modified "
                "or signed with a different key"
            )
        return cls(body=body), True

    @property
    def subject(self) -> str:
        """The subject's digest, as `sha256:<hex>`."""
        return "sha256:" + str(self.body["subject"][0]["digest"].get("sha256"))

    @staticmethod
    def read(path: pathlib.Path) -> dict[str, Any]:
        """Reads an attestation file.

        Args:
            path: Path of the JSON file.

        Returns:
            The parsed JSON object.

        Raises:
            ArtifactError: If the file cannot be read or parsed, or does not
                hold a JSON object.
        """
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise errors.ArtifactError(f"cannot read {path.name}") from error
        if not isinstance(document, dict):
            raise errors.ArtifactError(f"{path.name} is not an object")
        return document


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folder:
    """A service folder and the key its statements are signed with.

    Attributes:
        path: The service folder.
        key: Signing key, or None to resolve it from the environment.
    """

    path: pathlib.Path
    key: str | bytes | None = None

    def persist(self, name: str, statement: Statement) -> Envelope:
        """Signs a statement and writes it into the folder deterministically.

        Keys are sorted and the file ends with a newline.

        Args:
            name: The file's name inside the folder.
            statement: The statement to sign and write.

        Returns:
            The signed (or unsigned, without a key) document that was written.
        """
        document = statement.envelope(self.key)
        (self.path / name).write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return document

    def stamp(self, digest: str, builder: str, base: str) -> Envelope:
        """Writes `provenance.json` for the packaged service folder.

        The materials are those files of `MATERIAL_FILES` that exist in the
        folder.

        Args:
            digest: Manifest digest of the model bundle (the subject).
            builder: Identifier of the builder, recorded in the predicate.
            base: Pinned base image, recorded in the predicate.

        Returns:
            The signed (or unsigned, without a key) document that was written.
        """
        materials = [
            {
                "name": name,
                "digest": {
                    "sha256": provenance.Digest.file(
                        self.path / name
                    ).removeprefix("sha256:")
                },
            }
            for name in MATERIAL_FILES
            if (self.path / name).exists()
        ]
        statement = Statement.make(
            "model",
            digest,
            SERVICE_PREDICATE,
            {"builder": builder, "base_image": base, "materials": materials},
        )
        return self.persist(PROVENANCE_FILE, statement)

    def discrepancies(self, statement: Statement) -> list[str]:
        """Lists materials of a service statement that differ from the folder.

        Args:
            statement: The verified statement, whose predicate lists the
                materials.

        Returns:
            One message per material that is missing or whose digest has
            changed; empty if all match.
        """
        problems = []
        for item in statement.body.get("predicate", {}).get("materials", []):
            path = self.path / str(item.get("name", ""))
            if not path.is_file():
                problems.append(f"{item.get('name')} is missing")
            elif provenance.Digest.file(path) != "sha256:" + str(
                item.get("digest", {}).get("sha256")
            ):
                problems.append(f"{item.get('name')} was modified")
        return problems

    def bind(self, image: str, lock: Mapping[str, str]) -> Envelope:
        """Writes `image-attestation.json`, binding an image to its provenance.

        Args:
            image: Digest of the built image (the subject); the folder's
                `provenance.json` must exist.
            lock: The base image lock record (image and digest).

        Returns:
            The signed (or unsigned, without a key) document that was written.
        """
        digest = provenance.Digest.file(self.path / PROVENANCE_FILE)
        statement = Statement.make(
            "image",
            image,
            IMAGE_PREDICATE,
            {
                "provenance_sha256": digest.removeprefix("sha256:"),
                "base_image": dict(lock),
            },
        )
        return self.persist(IMAGE_ATTESTATION_FILE, statement)

    def vouch(self, image: str, required: bool = True) -> Statement:
        """Verifies that `image` was attested for this folder.

        Args:
            image: Digest the image is expected to have, as `sha256:<hex>`.
            required: Whether an unsigned or unverifiable attestation is
                refused.

        Returns:
            The verified attestation statement.

        Raises:
            ArtifactError: If the attestation file cannot be read or is not a
                valid statement, the signature is wrong or (when required)
                missing, the image digest differs, or the provenance file is
                not the one attested.
        """
        statement, signed = Statement.authenticate(
            Statement.read(self.path / IMAGE_ATTESTATION_FILE), self.key
        )
        if required and not signed:
            logger.debug("refused an image attestation that is not verified")
            raise errors.ArtifactError("image attestation is not verified")
        if statement.subject != image:
            logger.debug("refused an attestation for another image digest")
            raise errors.ArtifactError(
                "image attestation is for a different image digest"
            )
        attested = statement.body["predicate"].get("provenance_sha256")
        if "sha256:" + str(attested) != provenance.Digest.file(
            self.path / PROVENANCE_FILE
        ):
            logger.debug("refused a provenance file that was not attested")
            raise errors.ArtifactError(
                "provenance file differs from the attested"
            )
        return statement


class Command:
    """The command line the generated `build.sh` runs."""

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        """The command line's parser.

        Returns:
            A parser with the `image` subcommand.
        """
        found = argparse.ArgumentParser(
            description=__doc__.split("\n\n")[0]  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        )
        actions = found.add_subparsers(dest="action", required=True)
        image = actions.add_parser("image", help="attest a built image")
        image.add_argument("--folder", type=pathlib.Path, required=True)
        image.add_argument("--metadata", type=pathlib.Path, required=True)
        image.add_argument("--lock", type=pathlib.Path, required=True)
        return found

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Runs the command line used by the generated `build.sh`.

        Args:
            arguments: Command-line arguments; None reads `sys.argv`.

        Returns:
            0 after the image attestation is written, 1 if an input cannot be
            read or the attestation cannot be made (the error goes to
            stderr).
        """
        options = cls.parser().parse_args(arguments)
        try:
            metadata = json.loads(options.metadata.read_text(encoding="utf-8"))
            digest = metadata["containerimage.digest"]
            lock = json.loads(options.lock.read_text(encoding="utf-8"))
            folder = Folder(
                path=options.folder, key=signing.Signer.keying(None)
            )
            document = folder.bind(digest, lock)
        except (OSError, KeyError, ValueError, errors.ScmleError) as error:
            # handled: error printed to stderr, exit code 1, documented
            sys.stderr.write(f"error: {error}\n")
            return 1
        signed = document["signature"] is not None
        logger.info("attested one image")
        sys.stdout.write(f"attested {digest} (signed={signed})\n")
        return 0


if __name__ == "__main__":
    sys.exit(Command.main())
