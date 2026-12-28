"""The locked test set that records its opening in the custody journal.

`Custodian` wraps a run's locked test set so that its opening is written to
the run's custody journal (`scmle.assurance.custody.journal`) before any
test row is released.
"""

import logging

import pandas

from scmle.assurance.custody import journal
from scmle.data.splitting import splitters

logger = logging.getLogger(__name__)


class Custodian(splitters.Lockbox):
    """A locked test set that records its opening before it opens.

    Attributes:
        inner: The test set it guards.
        journal: Where the opening is recorded.
    """

    def __init__(self, inner: splitters.Lockbox, book: journal.Journal) -> None:
        """Wraps a test set.

        Args:
            inner: The test set.
            book: The run's journal.
        """
        self.inner = inner
        self.journal = book

    @property
    def ids(self) -> tuple[int, ...]:
        """The guarded set's row ids."""
        return self.inner.ids

    @ids.setter
    def ids(self, value: tuple[int, ...]) -> None:
        """Sets the guarded set's row ids."""
        self.inner.ids = value

    @property
    def opened(self) -> bool:
        """Whether the guarded set was released."""
        return self.inner.opened

    @opened.setter
    def opened(self, value: bool) -> None:
        """Sets whether the guarded set was released."""
        self.inner.opened = value

    def mint(self) -> str:
        """Returns the guarded set's release token.

        Returns:
            The token.
        """
        return self.inner.mint()

    def bind(self, binding: str) -> None:
        """Binds the guarded set.

        Args:
            binding: Digest of the selection the release is meant to test.
        """
        self.inner.bind(binding)

    def open(
        self, token: str, binding: str | None = None
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Records the opening, then releases the guarded set.

        The record comes first, so a crash after the release cannot lose it.

        Args:
            token: The token from `mint`.
            binding: The binding fixed by `bind`.

        Returns:
            Test features and labels.
        """
        self.journal.witness()
        return self.inner.open(token, binding)

    def close(self) -> None:
        """Releases the guarded set's resources."""
        self.inner.close()
