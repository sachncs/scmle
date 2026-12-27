"""Keyed random streams for qualification code.

Each stream is derived from (run seed, component name, index) through
`numpy.random.SeedSequence`. The name is hashed with SHA-256, never with
Python's salted `hash`, so a stream is identical across processes and
interpreter builds. Because a stream depends only on its own key, adding or
reordering a check never changes another check's draws.
"""

import dataclasses
import hashlib
import logging

import numpy

from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

NAME_WORDS = 4
UINT32_BYTES = 4


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stream:
    """The key of one random stream: run seed, component name and index.

    Attributes:
        seed: The run's seed; a non-negative integer (a bool is rejected).
        component: Stable name of the check or detector, with surrounding
            whitespace removed.
        index: Repeat counter for components that draw several streams; a
            non-negative integer.
    """

    seed: int
    component: str
    index: int = 0

    def __post_init__(self) -> None:
        """Checks the key and trims the component name.

        Raises:
            InputError: If the seed or index is not a non-negative integer
                or the component name is blank.
        """
        qualification.Field(name="run_seed").count(self.seed)
        qualification.Field(name="index").count(self.index)
        name = self.component.strip()
        if not name:
            raise errors.InputError("component must not be empty")
        object.__setattr__(self, "component", name)

    def words(self) -> tuple[int, ...]:
        """Returns stable 32-bit words derived from the component name.

        Returns:
            The first four words of the name's SHA-256 digest, each read as
            a big-endian unsigned 32-bit integer.
        """
        digest = hashlib.sha256(self.component.encode("utf-8")).digest()
        return tuple(
            int.from_bytes(digest[i : i + UINT32_BYTES], "big")
            for i in range(0, NAME_WORDS * UINT32_BYTES, UINT32_BYTES)
        )

    def sequence(self) -> numpy.random.SeedSequence:
        """Returns the seed sequence of this stream.

        Returns:
            A sequence that depends only on the seed, component and index.
        """
        return numpy.random.SeedSequence(
            entropy=self.seed, spawn_key=(*self.words(), self.index)
        )

    def spawn(self) -> numpy.random.Generator:
        """Returns the random generator of this stream.

        Returns:
            A NumPy generator that depends only on the seed, component and
            index.
        """
        return numpy.random.default_rng(self.sequence())

    def narrow(self) -> int:
        """Returns a 32-bit integer seed for libraries that take `random_state`.

        Returns:
            An integer derived from the stream's seed sequence, the same for
            the same key.
        """
        state = self.sequence().generate_state(1)
        return int(state[0])

    def path(self) -> qualification.SeedPath:
        """Returns the key to record on a `Check` or `Certificate`.

        Returns:
            The triple (run seed, trimmed component name, index) that
            identifies the random stream.
        """
        return (self.seed, self.component, self.index)
