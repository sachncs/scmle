"""Everything a service checks before it deserializes the model.

Bundles are pickle-based and loading one runs code, so the service decides
whether to trust a folder first, using only hashing and JSON: the bundle's
signature, the checksum of every file the manifest lists, the provenance
statement (signature, bundle digest, build materials) and the environment
rules. Only then is the bundle loaded.
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
from typing import Self

from scmle.artifacts import bundle
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.deploy import attest
from scmle.deploy import contract
from scmle.deploy import provenance

logger = logging.getLogger(__name__)

TRUSTED = "SCMLE_TRUSTED"
ENVIRONMENT = "SCMLE_ENV"
SIGNING_KEY = "SCMLE_SIGNING_KEY"


PUBLISHED_KEYS = frozenset({"scmle-local-demo-signing-key-published-fixture"})
ALLOW_PUBLISHED_KEY = "SCMLE_ALLOW_PUBLISHED_KEY"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verified:
    """What was established about a service folder before loading.

    Attributes:
        digest: Digest of the bundle manifest.
        signed: Whether the bundle's signature verified.
        verified: Whether a provenance statement was present and its
            signature verified.
        trusted: Whether the unsigned bundle is loaded on the strength of
            `SCMLE_TRUSTED=1` (never true for a signed bundle).
        production: Whether the environment declares itself production.
    """

    digest: str
    signed: bool
    verified: bool
    trusted: bool
    production: bool

    @staticmethod
    def refuse(
        key: str | None, production: bool, allowed: bool = False
    ) -> None:
        """Raises when production is given a key that is published in the repo.

        `allowed` is the explicit, named opt-out the local demo sets; nothing
        else should.

        Args:
            key: The signing key in use, or None.
            production: Whether the environment is production.
            allowed: Whether the opt-out was set.

        Raises:
            ArtifactError: If `production` is true, `key` is one of
                `PUBLISHED_KEYS` and `allowed` is false.
        """
        if production and key in PUBLISHED_KEYS and not allowed:
            logger.debug("refusing the published demo key in production")
            raise errors.ArtifactError(
                "the signing key is the published demo fixture; configure a "
                f"managed key with ${SIGNING_KEY} or "
                f"${signing.SIGNING_KEY_FILE_ENV}"
            )

    @staticmethod
    def audit(directory: pathlib.Path) -> None:
        """Checks the checksum of every file the manifest lists, unparsed.

        Args:
            directory: Bundle directory with its manifest.

        Raises:
            ArtifactError: If the manifest cannot be read or lists no files, a
                listed file is missing, or a checksum differs.
        """
        try:
            manifest = json.loads(
                (directory / bundle.MANIFEST_FILE).read_text(encoding="utf-8")
            )
            listed = manifest["files"]
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError) as error:
            logger.debug("refusing a bundle with unreadable metadata")
            raise errors.ArtifactError(
                "invalid model bundle metadata"
            ) from error
        for name, recorded in sorted(listed.items()):
            path = directory / name
            if not path.is_file():
                raise errors.ArtifactError(f"missing {name}")
            if bundle.Manifest.checksum(path) != recorded:
                raise errors.ArtifactError(
                    f"checksum mismatch: {name} was modified or corrupted"
                )

    @classmethod
    def inspect(
        cls, folder: str | pathlib.Path, environ: Mapping[str, str]
    ) -> Self:
        """Verifies a service folder without deserializing anything.

        In production the bundle must be signed, the provenance statement must
        be present and verify, and `SCMLE_TRUSTED=1` is refused. Elsewhere an
        unsigned bundle is accepted only with `SCMLE_TRUSTED=1`.

        Args:
            folder: Service folder with a `model` directory and, optionally,
                the provenance statement.
            environ: The environment (`SCMLE_ENV`, `SCMLE_TRUSTED`, the
                signing key settings).

        Returns:
            What was established about the folder.

        Raises:
            ArtifactError: On any failed check; nothing has been loaded.
        """
        production = (
            environ.get(ENVIRONMENT, "").strip().lower() == contract.PRODUCTION
        )
        trusted = environ.get(TRUSTED) == "1"
        if trusted and production:
            raise errors.ArtifactError(
                f"{TRUSTED}=1 is refused when {ENVIRONMENT}=production: sign "
                "the bundle and supply the signing key instead"
            )
        root = pathlib.Path(folder)
        directory = root / "model"
        key = signing.Signer.lookup(environ)
        cls.refuse(key, production, environ.get(ALLOW_PUBLISHED_KEY) == "1")
        digest = provenance.Digest.directory(directory)
        signed = bundle.Signature.verify(directory, key)
        if not signed and (production or not trusted):
            raise errors.ArtifactError(
                "refusing to load an unauthenticated bundle: it is "
                "pickle-based and loading executes code. Sign the bundle and "
                f"set ${SIGNING_KEY}"
            )
        cls.audit(directory)
        verified = False
        statement = root / attest.PROVENANCE_FILE
        if statement.exists():
            found, verified = attest.Statement.authenticate(
                attest.Statement.read(statement), key
            )
            if found.subject != digest:
                raise errors.ArtifactError(
                    "provenance names a different bundle digest than the one "
                    "in the folder"
                )
            problems = attest.Folder(path=root).discrepancies(found)
            if problems:
                raise errors.ArtifactError(
                    "build materials changed since packaging: "
                    + "; ".join(problems)
                )
        if production and not verified:
            raise errors.ArtifactError(
                "production requires a signed provenance statement that "
                "verifies"
            )
        logger.info(
            "service folder verified: signed=%s provenance=%s", signed, verified
        )
        return cls(
            digest=digest,
            signed=signed,
            verified=verified,
            trusted=trusted and not signed,
            production=production,
        )
