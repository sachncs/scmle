"""The text kind: plain-text and Markdown files read into rows.

It is the document kind (`document.Document`) declared under the `text`
modality, as the in-memory `preparers.document.Plaintext` is the document
preparer under it: a directory of class folders or a listing table, one row
per text with its character, token and page counts, keyed by its id joined
with its near-duplicate cluster so the shared splitter keeps copies on one
side.
Unlike the document kind it reads no PDF: a text source that lists one is
refused by name rather than read through an optional extra.
"""

import logging
import pathlib

import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.data.modalities.document
from scmle.pipeline.kinds import document

logger = logging.getLogger(__name__)

REFUSED = frozenset({".pdf"})
"""File suffixes a text source may not list: they are not plain text."""


class Text(document.Document):
    """Plain-text and Markdown files read into one row each.

    Attributes:
        name: "text".
        reader: The bounded text reader, with no PDF reader.
        kin: The near-duplicate clustering behind the split key.
    """

    name = "text"
    evidence = "tests/unit/test_lifecycle_kinds.py"

    def __init__(self) -> None:
        """Binds a reader with no PDF reader and the default clustering."""
        super().__init__(reader=scmle.data.modalities.document.Reader())

    def named(self, source: pathlib.Path) -> list[pathlib.Path]:
        """The files a text source lists, before any is read.

        Args:
            source: A directory of class folders or a listing table.

        Returns:
            The document files of the folders, or the files the listing's
            `document.PATH` column names; none for a missing source or a
            listing of texts only.
        """
        if source.is_dir():
            return [entry[0] for entry in self.gather(source)]
        if not source.exists():
            return []
        listing = self.catalogue(source, document.IDENTITY)
        if document.PATH not in listing.columns:
            return []
        return [
            source.parent / value
            for value in listing[document.PATH]
            if isinstance(value, str) and value.strip()
        ]

    def load(
        self, spec: tasks.Config
    ) -> tuple[list[scmle.data.modalities.document.Sample], pandas.DataFrame]:
        """Reads the texts and their listing, refusing a PDF first.

        Args:
            spec: The run's specification.

        Returns:
            The texts, in listing order, and the listing's other columns
            with the target (`document.Document.load`).

        Raises:
            DataError: If the source lists a PDF, or cannot be read as the
                document kind reads it.
        """
        refused = sorted(
            str(path)
            for path in self.named(pathlib.Path(spec.data.uri))
            if path.suffix.lower() in REFUSED
        )
        if refused:
            raise errors.DataError(
                f"the text kind reads plain text and Markdown, not "
                f"{len(refused)} pdf file(s); declare the document modality "
                "to read them",
                {"uri": spec.data.uri, "files": refused[:10]},
            )
        return super().load(spec)

    def limits(self) -> tuple[str, ...]:
        """The boundaries the text capability states.

        Returns:
            Plain statements of what the kind does not cover.
        """
        return (
            "UTF-8 plain text and Markdown only; no PDF and no OCR",
            (
                "bag-of-words (TF-IDF) text features, not semantic "
                "embeddings unless data.text_encoding is 'embedding'"
            ),
            "a served model reads rows built by `Text.rows`",
        )


TEXT = Text()
"""The text kind."""


__all__ = ["REFUSED", "TEXT", "Text"]
