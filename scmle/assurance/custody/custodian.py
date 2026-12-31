"""The locked test set that records its opening in the custody journal.

`Custodian` wraps a run's locked test set so that its opening is written to
the run's custody journal (`scmle.assurance.custody.journal`) before any
test row is released.
"""

import logging
from typing import ClassVar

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

    shared: ClassVar[frozenset[str]] = frozenset({"ids", "opened"})
    """The `Lockbox` attributes read from and written to the guarded set."""

    def __getattr__(self, name: str) -> object:
        """Reads the guarded set's row ids and release state.

        Only called for an attribute this wrapper does not hold, so `ids`
        and `opened` always come from the guarded set.

        Args:
            name: The attribute name.

        Returns:
            The guarded set's attribute of that name.

        Raises:
            AttributeError: For any attribute but `ids` and `opened`.
        """
        inner = vars(self).get("inner")
        if name in self.shared and inner is not None:
            return getattr(inner, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: object) -> None:
        """Writes `ids` and `opened` to the guarded set, any other here.

        Args:
            name: The attribute name.
            value: Its new value.
        """
        if name in self.shared:
            setattr(self.inner, name, value)
        else:
            super().__setattr__(name, value)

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
