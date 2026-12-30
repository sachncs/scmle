r"""Base images pinned by digest, and resolving a tag to its digest.

A Dockerfile never trusts a tag. `PINNED` records the digest of the
multi-architecture index (so amd64 and arm64 builds use the same base) of
each Python base image scmle builds on, resolved on `PINNED_AT`; generated
Dockerfiles default to it. The placeholder digest stays refused by every
build, for a base that is not pinned. `resolve` asks the registry again (to
refresh a pin or to pin another base), `argument` prints the `--build-arg`
value of a lock, `check` fails if a lock is missing, malformed or still the
placeholder, and `pinned` prints a recorded pin.

    python -m scmle.deploy.base_image resolve --image python:3.12-slim \
        --output base-image.lock.json
    docker build --build-arg BASE_IMAGE="$(python -m scmle.deploy.base_image \
        argument --lock base-image.lock.json)" .

Resolving speaks the registry protocol (distribution spec v2): an anonymous
`HEAD` of the manifest, and on a `401` the bearer token its
`WWW-Authenticate` challenge names. A registry on `localhost` is spoken to
over plain HTTP, as Docker does.
"""

import abc
import argparse
from collections.abc import Callable
import dataclasses
import datetime
import http
import json
import logging
import pathlib
import re
import sys
from typing import Any
from typing import ClassVar
import urllib.error
import urllib.parse
import urllib.request

from scmle.contracts import errors
from scmle.deploy import contract

logger = logging.getLogger(__name__)

PLACEHOLDER = "sha256:" + "0" * 64
INDEX_TYPES = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
)
DEFAULT_REGISTRY = "registry-1.docker.io"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
CHALLENGE = re.compile(r'(\w+)="([^"]*)"')
PINNED_AT = "2026-11-19"
PINNED = {
    "python:3.11-slim": "sha256:"
    "07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535",
    "python:3.12-slim": "sha256:"
    "5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b",
    "python:3.13-slim": "sha256:"
    "e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90",
    "python:3.14-slim": "sha256:"
    "9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f",
}
IMAGE_PATTERN = re.compile(
    r"(?:(?P<registry>[a-z0-9.-]+(?::[0-9]+)?)/)?"
    r"(?P<repository>[a-z0-9][a-z0-9._/-]*):(?P<tag>[A-Za-z0-9._-]+)"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Client:
    """Speaks the registry protocol to one registry.

    Attributes:
        base: The registry's base URL.
        timeout: Seconds to wait for each request.
    """

    base: str
    timeout: float = 30.0

    @staticmethod
    def origin(registry: str) -> str:
        """Builds the base URL of a registry.

        Args:
            registry: The registry host, with an optional port.

        Returns:
            `http://` for a registry on this machine, otherwise `https://`.
        """
        host = registry.rsplit(":", 1)[0] if "]" not in registry else registry
        local = host in LOCAL_HOSTS or registry.startswith("[::1]")
        return f"{'http' if local else 'https'}://{registry}"

    def authorize(self, challenge: str) -> str:
        """Fetches the bearer token a registry's challenge asks for.

        Args:
            challenge: The `WWW-Authenticate` header of the `401`; the token
                realm must use the base URL's scheme or `https`.

        Returns:
            The token.

        Raises:
            ArtifactError: If the challenge is not a bearer challenge, its
                realm is not HTTP(S), or the reply holds no token.
        """
        scheme, rest = [*challenge.split(" ", 1), ""][:2]
        fields = dict(CHALLENGE.findall(rest))
        realm = fields.pop("realm", "")
        allowed = {"https", urllib.parse.urlsplit(self.base).scheme}
        if scheme.lower() != "bearer" or urllib.parse.urlsplit(
            realm
        ).scheme not in (allowed):
            logger.debug("refused an unsupported registry challenge")
            raise errors.ArtifactError(
                f"unsupported registry challenge {challenge!r}"
            )
        address = (
            f"{realm}?{urllib.parse.urlencode(fields)}" if fields else realm
        )
        request = urllib.request.Request(address)  # noqa: S310 -- the scheme is checked above
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310 -- the scheme is checked above  # nosec B310
                body = json.loads(reply.read())
            token: str = body.get("token") or body["access_token"]
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            AttributeError,
        ) as error:
            raise errors.ArtifactError(f"no token from {realm}") from error
        return token

    def head(self, address: str, headers: dict[str, str]) -> str:
        """Asks for a manifest's media type and digest.

        Args:
            address: The manifest URL.
            headers: Request headers.

        Returns:
            `<media type> <digest>`.
        """
        request = urllib.request.Request(  # noqa: S310 -- http(s) by construction
            address, method="HEAD", headers=headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310 -- http(s) by construction  # nosec B310
            kind = reply.headers.get("Content-Type", "").split(";")[0]
            return f"{kind} {reply.headers.get('Docker-Content-Digest', '')}"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Image:
    """An image reference split into its parts.

    Attributes:
        name: The reference as written, `[registry/]repository:tag`.
        registry: The registry host.
        repository: The repository, with `library/` for official images.
        tag: The tag.
    """

    name: str
    registry: str
    repository: str
    tag: str

    @classmethod
    def parse(cls, image: str) -> "Image":
        """Splits `repo:tag` into registry, repository and tag.

        Docker Hub is assumed when no registry is given, and official images
        get the `library/` prefix.

        Args:
            image: Image reference in the form `[registry/]repository:tag`.

        Returns:
            The parts of the reference.

        Raises:
            ConfigError: If the reference is not `repository:tag` (a digest
                or a missing tag is refused).
        """
        match = IMAGE_PATTERN.fullmatch(image)
        if match is None or "@" in image:
            logger.debug("refused an image reference that is not repo:tag")
            raise errors.ConfigError(f"expected repository:tag, got {image!r}")
        registry = match["registry"]
        repository = match["repository"]
        if registry is None or ("." not in registry and ":" not in registry):
            if registry is not None:
                repository = f"{registry}/{repository}"
            registry = DEFAULT_REGISTRY
        if registry == DEFAULT_REGISTRY and "/" not in repository:
            repository = f"library/{repository}"
        return cls(
            name=image,
            registry=registry,
            repository=repository,
            tag=match["tag"],
        )

    @classmethod
    def pinned(cls, image: str) -> str:
        """Returns the recorded digest of a base image.

        Args:
            image: `repository:tag`.

        Returns:
            The digest recorded in `PINNED`, or `PLACEHOLDER` (which every
            build refuses) for a base that is not pinned.

        Raises:
            ConfigError: If the reference is not `repository:tag`.
        """
        cls.parse(image)
        return PINNED.get(image, PLACEHOLDER)

    def query(self, timeout: float = 30.0) -> str:
        """Asks the registry for the digest of the index behind the image.

        Args:
            timeout: Seconds to wait for each registry request.

        Returns:
            The `Docker-Content-Digest` of the image index.

        Raises:
            ArtifactError: If the registry cannot be reached, refuses the
                request, or answers with something other than a
                multi-architecture index.
        """
        client = Client(base=Client.origin(self.registry), timeout=timeout)
        address = f"{client.base}/v2/{self.repository}/manifests/{self.tag}"
        headers = {"Accept": ", ".join(INDEX_TYPES)}
        try:
            try:
                answer = client.head(address, headers)
            except urllib.error.HTTPError as error:
                challenge = error.headers.get("WWW-Authenticate", "")
                if error.code != http.HTTPStatus.UNAUTHORIZED or not challenge:
                    raise
                token = client.authorize(challenge)
                headers["Authorization"] = f"Bearer {token}"
                answer = client.head(address, headers)
        except urllib.error.HTTPError as error:
            raise errors.ArtifactError(
                f"{self.name}: the registry answered {error.code}"
            ) from error
        except OSError as error:
            raise errors.ArtifactError(f"{self.name}: {error}") from error
        kind, digest = answer.split(" ", 1)
        if kind not in INDEX_TYPES:
            raise errors.ArtifactError(
                f"{self.name} is not a multi-architecture index "
                f"({kind or 'unknown'})"
            )
        return digest


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lock:
    """A base image pinned to a digest.

    Attributes:
        image: `repository:tag`.
        digest: The digest the tag resolved to.
        resolved: ISO-8601 UTC time of the resolution, or None for a lock
            read back from its file.
    """

    image: str
    digest: str
    resolved: str | None = None

    @classmethod
    def resolve(
        cls, image: str, fetch: Callable[[str], str] | None = None
    ) -> "Lock":
        """Resolves `image` to its current digest.

        Args:
            image: `repository:tag`.
            fetch: Replaces the registry call (tests).

        Returns:
            The lock, stamped with the current UTC time.

        Raises:
            ConfigError: If the registry returns the placeholder digest. A
                reply that is not a `sha256:` digest, or an image that is not
                `repository:tag`, is refused with the same error.
        """
        parsed = Image.parse(image)
        digest = parsed.query() if fetch is None else fetch(image)
        contract.Field(value=digest, name="resolved digest").digest()
        if digest == PLACEHOLDER:
            logger.debug("refused the placeholder digest from the registry")
            raise errors.ConfigError("the registry returned the placeholder")
        logger.info("resolved one base image to its digest")
        return cls(
            image=image,
            digest=digest,
            resolved=datetime.datetime.now(datetime.UTC).isoformat(),
        )

    @classmethod
    def read(cls, path: str | pathlib.Path) -> "Lock":
        """Reads and validates a lock; refuses the placeholder.

        Args:
            path: Path of the lock file written by `resolve`.

        Returns:
            The lock's image and digest.

        Raises:
            ArtifactError: If the lock is missing, unreadable or unresolved.
        """
        try:
            record = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
            digest = record["digest"]
            image = record["image"]
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ) as error:
            raise errors.ArtifactError(
                f"cannot read base image lock {path}"
            ) from error
        contract.Field(value=digest, name="base image lock digest").digest()
        if digest == PLACEHOLDER:
            logger.debug("refused a lock that is still the placeholder")
            raise errors.ArtifactError(
                "the base image digest is still the placeholder: run "
                "`python -m scmle.deploy.base_image resolve` first"
            )
        Image.parse(image)
        return cls(image=image, digest=digest)

    def encode(self) -> dict[str, str]:
        """Builds the lock file's record.

        Returns:
            A dict with `image` and `digest`, and `resolved_at` when the lock
            was resolved rather than read.
        """
        record = {"image": self.image, "digest": self.digest}
        if self.resolved is not None:
            record["resolved_at"] = self.resolved
        return record


class Action(abc.ABC):
    """One subcommand of the command line, registered by its name.

    Attributes:
        name: The subcommand's name.
        text: The subcommand's help, or None.
        known: Every registered action by name.
    """

    name: ClassVar[str] = ""
    text: ClassVar[str | None] = None
    known: ClassVar[dict[str, type["Action"]]] = {}

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a concrete action under its name.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        if cls.name:
            Action.known[cls.name] = cls

    @abc.abstractmethod
    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds the action's arguments.

        Args:
            parser: The subcommand's parser.
        """

    @abc.abstractmethod
    def run(self, options: argparse.Namespace) -> str:
        """Performs the action.

        Args:
            options: The parsed arguments.

        Returns:
            The line written to stdout.
        """


class Resolve(Action):
    """Asks the registry and writes the lock."""

    name = "resolve"
    text = "ask the registry"

    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds `--image` and `--output`.

        Args:
            parser: The subcommand's parser.
        """
        parser.add_argument("--image", required=True)
        parser.add_argument("--output", required=True)

    def run(self, options: argparse.Namespace) -> str:
        """Resolves `--image` and writes the lock to `--output`.

        Args:
            options: The parsed arguments.

        Returns:
            `image -> digest`.
        """
        lock = Lock.resolve(options.image)
        pathlib.Path(options.output).write_text(
            json.dumps(lock.encode(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return f"{options.image} -> {lock.digest}"


class Argument(Action):
    """Prints the `--build-arg` value of a lock."""

    name = "argument"

    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds `--lock`.

        Args:
            parser: The subcommand's parser.
        """
        parser.add_argument("--lock", required=True)

    def run(self, options: argparse.Namespace) -> str:
        """Reads `--lock`.

        Args:
            options: The parsed arguments.

        Returns:
            `repository@digest`.
        """
        lock = Lock.read(options.lock)
        return f"{lock.image.rsplit(':', 1)[0]}@{lock.digest}"


class Check(Argument):
    """Fails if a lock is missing, malformed or still the placeholder."""

    name = "check"

    def run(self, options: argparse.Namespace) -> str:
        """Reads `--lock`.

        Args:
            options: The parsed arguments.

        Returns:
            The confirmation line.
        """
        lock = Lock.read(options.lock)
        return f"ok: {lock.image} pinned to {lock.digest}"


class Pinned(Action):
    """Prints a recorded pin."""

    name = "pinned"
    text = "print a recorded pin"

    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds `--image`.

        Args:
            parser: The subcommand's parser.
        """
        parser.add_argument("--image", required=True)

    def run(self, options: argparse.Namespace) -> str:
        """Looks up the pin of `--image`.

        Args:
            options: The parsed arguments.

        Returns:
            `repository@digest`.

        Raises:
            ConfigError: If the image is not pinned.
        """
        digest = Image.pinned(options.image)
        if digest == PLACEHOLDER:
            raise errors.ConfigError(f"{options.image} is not pinned")
        return f"{options.image.rsplit(':', 1)[0]}@{digest}"


class Command:
    """The `python -m scmle.deploy.base_image` command line."""

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        """The command line's parser.

        Returns:
            A parser with one subcommand per registered `Action`.
        """
        found = argparse.ArgumentParser(
            description=__doc__.split("\n\n")[0]  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        )
        actions = found.add_subparsers(dest="action", required=True)
        for name, kind in Action.known.items():
            kind().options(actions.add_parser(name, help=kind.text))
        return found

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Runs the command line (`resolve`, `argument`, `check` or `pinned`).

        Args:
            arguments: Command-line arguments; None reads `sys.argv`.

        Returns:
            0 on success, 1 if the action fails (the error goes to stderr).
        """
        options = cls.parser().parse_args(arguments)
        try:
            line = Action.known[options.action]().run(options)
        except (errors.ScmleError, OSError, KeyError, ValueError) as error:
            # handled: reported on stderr with exit status 1
            sys.stderr.write(f"error: {error}\n")
            return 1
        sys.stdout.write(line + "\n")
        return 0


if __name__ == "__main__":
    sys.exit(Command.main())
