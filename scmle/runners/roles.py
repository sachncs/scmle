"""Separate roles for training and serving.

A role lists the object-store prefixes it may read and write. Training may
read data and write its own run records, checkpoints and artifacts; serving
may read released bundles and write only its audit trail. Neither can do what
the other does: training cannot write `bundles/` (so it cannot activate a
model) and serving cannot write `runs/` (so it cannot alter a training
record). Releasing a bundle is a third act that needs an approval, outside
both roles.

`Store` enforces a role in process; on shared infrastructure the same
table is the policy of two distinct identities (`Identities.check` refuses
to run a job with the serving identity).
"""

import dataclasses
import logging

from scmle.contracts import errors
from scmle.storage import objectstore

logger = logging.getLogger(__name__)


class DeniedError(errors.ScmleError):
    """A role tried to touch a prefix it was not given."""

    category = "role_denied"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Role:
    """What one identity may do.

    Attributes:
        name: Role name.
        reads: Key prefixes it may read, list and head.
        writes: Key prefixes it may write and delete.
    """

    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]

    def read(self, key: str) -> bool:
        """Reports whether `key` may be read.

        Args:
            key: Object key.

        Returns:
            True if the key starts with one of the readable prefixes.
        """
        return key.startswith(self.reads)

    def permits(self, key: str) -> bool:
        """Reports whether `key` may be written.

        Args:
            key: Object key.

        Returns:
            True if the key starts with one of the writable prefixes.
        """
        return key.startswith(self.writes)

    def separate(self, serving: "Role") -> None:
        """Refuses a serving role that overlaps this training role.

        Args:
            serving: The serving role.

        Raises:
            ConfigError: If the two share a name, a write prefix, or if this
                role can write `bundles/` or serving can write `runs/`.
        """
        if self.name == serving.name:
            raise errors.ConfigError("training and serving need distinct roles")
        for mine in self.writes:
            for theirs in serving.writes:
                if mine.startswith(theirs) or theirs.startswith(mine):
                    raise errors.ConfigError(
                        f"training and serving both write {mine!r}/{theirs!r}"
                    )
        if any(p.startswith("bundles/") for p in self.writes):
            raise errors.ConfigError("training must not write released bundles")
        if any(p.startswith("runs/") for p in serving.writes):
            raise errors.ConfigError("serving must not write training records")


TRAINING_ROLE = Role(
    name="training",
    reads=("data/", "runs/", "artifacts/"),
    writes=("runs/", "artifacts/", "evidence/"),
)
SERVING_ROLE = Role(
    name="serving",
    reads=("bundles/", "artifacts/"),
    writes=("audit/",),
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Identities:
    """The identity a training job runs as and the one serving uses.

    Attributes:
        training: Identity the training job runs as.
        serving: Identity the serving side uses.
    """

    training: str
    serving: str

    def check(self) -> None:
        """Refuses to run training as the serving identity.

        Raises:
            ConfigError: If the identities are equal or empty.
        """
        if not self.training or not self.serving:
            logger.debug("refused identities: one is unnamed")
            raise errors.ConfigError("both identities must be named")
        if self.training == self.serving:
            logger.debug("refused identities: training runs as serving")
            raise errors.ConfigError(
                "a training job must not run as the serving identity"
            )


class Store(objectstore.Depot):
    """A store that refuses what its role does not allow.

    Attributes:
        inner: The real store.
        role: The role enforced.
    """

    def __init__(self, inner: objectstore.Depot, role: Role) -> None:
        """Initializes the wrapper.

        Args:
            inner: The real store.
            role: The role to enforce.
        """
        super().__init__(inner.location)
        self.scheme = inner.scheme
        self.inner = inner
        self.role = role

    def read(self, key: str) -> None:
        """Raises unless the role may read `key`.

        Args:
            key: Object key or prefix.

        Raises:
            DeniedError: If the role may not read it.
        """
        if not self.role.read(key):
            raise DeniedError(f"role {self.role.name} may not read {key}")

    def permit(self, key: str) -> None:
        """Raises unless the role may write `key`.

        Args:
            key: Object key.

        Raises:
            DeniedError: If the role may not write it.
        """
        if not self.role.permits(key):
            raise DeniedError(f"role {self.role.name} may not write {key}")

    def put(
        self,
        key: str,
        data: bytes,
        *,
        exclusive: bool = False,
        expected: str | None = None,
    ) -> objectstore.Metadata:
        """Stores `data` if the role may write `key` (see `Depot.put`).

        Args:
            key: The object key.
            data: The content to store.
            exclusive: Create the object only if none exists.
            expected: Replace only if the current version is this one.

        Returns:
            The metadata of the stored object.
        """
        self.permit(key)
        return self.inner.put(key, data, exclusive=exclusive, expected=expected)

    def get(self, key: str) -> tuple[bytes, objectstore.Metadata]:
        """Reads an object if the role may read it (see `Depot.get`).

        Args:
            key: The object key.

        Returns:
            The content and the object's metadata.
        """
        self.read(key)
        return self.inner.get(key)

    def head(self, key: str) -> objectstore.Metadata:
        """Reads metadata if the role may read the key (see `Depot.head`).

        Args:
            key: The object key.

        Returns:
            The object's metadata.
        """
        self.read(key)
        return self.inner.head(key)

    def catalog(self, prefix: str = "") -> list[objectstore.Metadata]:
        """Lists objects if the role may read the prefix (see `Depot`).

        A prefix the role may not read raises DeniedError from
        `read`.

        Args:
            prefix: Key prefix to list.

        Returns:
            The metadata of the matching objects.
        """
        self.read(prefix)
        return self.inner.catalog(prefix)

    def delete(self, key: str, *, expected: str | None = None) -> None:
        """Deletes an object if the role may write the key (see `Depot`).

        Args:
            key: The object key.
            expected: Remove only if the current version is this one.
        """
        self.permit(key)
        self.inner.delete(key, expected=expected)
