"""Deterministic CycloneDX SBOM generation from an environment lock."""

from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import re
from typing import Any
import uuid

from scmle.contracts import errors

logger = logging.getLogger(__name__)

COMPONENT_NAME = "scmle"
CYCLONEDX_VERSION = "1.5"
SBOM_SCHEMA = "https://cyclonedx.org/schema/bom-1.5.schema.json"
PACKAGE_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sbom:
    """The CycloneDX inventory of one pinned distribution set.

    It records package identities and versions only. License and
    vulnerability claims require authoritative package metadata and scanners,
    so it does not invent either field.

    Attributes:
        distributions: Mapping from distribution name to pinned version.
        software: Version of the software the SBOM describes.
        observed: ISO 8601 timestamp for the metadata; when None or empty,
            `build` takes the current time and `catalogue` the build time.
    """

    distributions: Mapping[str, str]
    software: str
    observed: str | None = None

    @staticmethod
    def componentize(name: str, version: str) -> dict[str, str]:
        """Returns the CycloneDX library component of one distribution.

        Args:
            name: Distribution name as written; it is normalized to lower case
                with hyphens.
            version: Pinned version.

        Returns:
            The component, identified by its PyPI package URL.

        Raises:
            InputError: If the name or the version is invalid.
        """
        normalized = name.strip().lower().replace("_", "-")
        if not normalized or PACKAGE_NAME.fullmatch(normalized) is None:
            raise errors.InputError(f"invalid distribution name: {name!r}")
        pinned = str(version).strip()
        if not pinned:
            raise errors.InputError(
                f"version for {normalized!r} must not be empty"
            )
        reference = f"pkg:pypi/{normalized}@{pinned}"
        return {
            "type": "library",
            "bom-ref": reference,
            "name": normalized,
            "version": str(version),
            "purl": reference,
        }

    def build(self, run: str) -> dict[str, Any]:
        """Builds the CycloneDX SBOM of the distributions.

        Args:
            run: Identifier of the run, recorded as a property and used to
                derive the serial number.

        Returns:
            The SBOM document. Its components follow the order of the given
            distribution names sorted as written, before normalization.

        Raises:
            InputError: If the run id, the software version or the
                distributions are empty, or a name or version is invalid.
        """
        if not run.strip():
            raise errors.InputError("run_id must not be empty")
        if not self.software.strip():
            raise errors.InputError("software_version must not be empty")
        if not self.distributions:
            raise errors.InputError("distributions must not be empty")
        ordered = sorted(self.distributions.items(), key=lambda item: item[0])
        components = [
            self.componentize(name, version) for name, version in ordered
        ]
        seed = json.dumps(
            {
                "run_id": run,
                "software_version": self.software,
                "components": components,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        serial = uuid.uuid5(
            uuid.NAMESPACE_URL,
            hashlib.sha256(seed.encode("utf-8")).hexdigest(),
        )
        moment = (
            self.observed or datetime.datetime.now(datetime.UTC).isoformat()
        )
        return {
            "bomFormat": "CycloneDX",
            "specVersion": CYCLONEDX_VERSION,
            "serialNumber": f"urn:uuid:{serial}",
            "version": 1,
            "$schema": SBOM_SCHEMA,
            "metadata": {
                "timestamp": moment,
                "component": {
                    "type": "application",
                    "bom-ref": COMPONENT_NAME,
                    "name": COMPONENT_NAME,
                    "version": self.software,
                },
                "properties": [{"name": "scmle.run_id", "value": run}],
            },
            "components": components,
        }

    @staticmethod
    def timestamp() -> str:
        """Returns the build time as `SOURCE_DATE_EPOCH` or the current time.

        The environment variable is used only when it holds digits; any other
        value falls back to the current time.

        Returns:
            An ISO 8601 UTC timestamp.
        """
        epoch = os.environ.get("SOURCE_DATE_EPOCH")
        if epoch is not None and epoch.isdigit():
            moment = datetime.datetime.fromtimestamp(int(epoch), datetime.UTC)
            return moment.isoformat()
        return datetime.datetime.now(datetime.UTC).isoformat()

    def catalogue(
        self, *, model: str, version: str, digest: str, image: str
    ) -> dict[str, Any]:
        """Builds the CycloneDX SBOM of a packaged service.

        On top of the Python distributions it lists the model bundle (by the
        SHA-256 of its manifest) and the base image (by reference only, with
        no digest), and a single dependency entry whose `ref` is `scmle` and
        whose `dependsOn` lists every component. The bundle digest also
        serves as the run id of the underlying SBOM.

        Args:
            model: Name of the packaged model.
            version: Version of the packaged model.
            digest: `sha256:`-prefixed digest of the bundle manifest.
            image: Reference of the base container image.

        Returns:
            The SBOM document with the model and the image appended as extra
            components and a `dependencies` entry listing every component
            reference, sorted.

        Raises:
            InputError: If `digest` is not a `sha256:` digest, or the
                underlying SBOM inputs are invalid.
        """
        if not digest.startswith("sha256:"):
            raise errors.InputError("bundle_digest must be a sha256: digest")
        stamped = dataclasses.replace(
            self, observed=self.observed or self.timestamp()
        )
        document = stamped.build(digest)
        reference = f"model:{model}@{digest}"
        document["components"] = [
            *document["components"],
            {
                "type": "machine-learning-model",
                "bom-ref": reference,
                "name": model,
                "version": version,
                "hashes": [
                    {
                        "alg": "SHA-256",
                        "content": digest.removeprefix("sha256:"),
                    }
                ],
            },
            {
                "type": "container",
                "bom-ref": f"image:{image}",
                "name": image.split(":", 1)[0],
                "version": image.split(":", 1)[-1],
            },
        ]
        document["dependencies"] = [
            {
                "ref": COMPONENT_NAME,
                "dependsOn": sorted(
                    [item["bom-ref"] for item in document["components"]]
                ),
            }
        ]
        logger.debug(
            "service SBOM lists %d components", len(document["components"])
        )
        return document
