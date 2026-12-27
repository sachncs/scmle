"""Bounded reading of text, Markdown and injected PDF documents."""

from collections.abc import Callable
from collections.abc import Sequence
import hashlib
import logging
import pathlib

from scmle.contracts import errors
from scmle.data.modalities.document.elements import DependencyError
from scmle.data.modalities.document.elements import DocumentError
from scmle.data.modalities.document.elements import Format
from scmle.data.modalities.document.elements import Layout
from scmle.data.modalities.document.sample import Sample

logger = logging.getLogger(__name__)

Source = bytes | str | pathlib.Path
"""A document source: already-acquired bytes or a local path."""

Paginator = Callable[[bytes], Sequence[str]]
"""Returns the page texts of PDF bytes, in page order."""

Extractor = Callable[[bytes, str, Format], Layout | None]
"""Returns layout evidence for raw bytes, a document id and its format."""


class Parsers:
    """Reads PDF pages and layout evidence through injected callbacks.

    Attributes:
        pdf: Optional callable that returns page text from PDF bytes.
        reader: Optional callable that returns layout evidence.
    """

    pdf: Paginator | None
    reader: Extractor | None

    def extract(self, data: bytes) -> str:
        """Reads PDF pages through the optional injected parser.

        Args:
            data: The PDF file.

        Returns:
            The page texts joined by form feeds.

        Raises:
            DependencyError: If no PDF reader was supplied or the
                reader fails with ImportError.
            DocumentError: If the reader fails with any other
                exception, returns no pages, or returns a page that is not
                text.
        """
        if self.pdf is None:
            logger.debug("refusing a PDF without a PDF reader")
            raise DependencyError(
                "PDF input requires the optional document parser extra",
                dependency="pypdf",
                extra="documents",
                details={"format": Format.PDF.value},
            )
        try:
            pages = tuple(self.pdf(data))
        except ImportError as error:
            logger.debug(
                "refusing a PDF: its reader is not installed", exc_info=True
            )
            raise DependencyError(
                "PDF input requires the optional document parser extra",
                dependency="pypdf",
                extra="documents",
                details={"format": Format.PDF.value},
            ) from error
        except Exception as error:
            logger.debug(
                "refusing a PDF its reader could not decode", exc_info=True
            )
            raise DocumentError(
                "PDF parser could not decode the source",
                "pdf_parse_error",
                {"format": Format.PDF.value},
            ) from error
        if not pages or any(not isinstance(page, str) for page in pages):
            logger.debug("refusing a PDF whose reader gave no page text")
            raise DocumentError(
                "PDF parser returned no valid page text",
                "pdf_empty_or_invalid",
                {"page_count": len(pages)},
            )
        return "\f".join(pages)

    def overlay(
        self,
        data: bytes,
        identifier: str,
        kind: Format,
    ) -> Layout | None:
        """Reads optional layout, OCR, or table evidence through a callback.

        Args:
            data: The raw source.
            identifier: Stable document identity passed to the callback.
            kind: Resolved format passed to the callback.

        Returns:
            The layout the callback returns, or None when no layout reader
            is set or the callback returns None.

        Raises:
            DependencyError: If the callback fails with ImportError.
            DocumentError: If the callback fails with any other
                exception or returns something other than a Layout
                or None.
        """
        if self.reader is None:
            return None
        try:
            layout = self.reader(data, identifier, kind)
        except ImportError as error:
            logger.debug(
                "refusing a layout: its extractor is not installed",
                exc_info=True,
            )
            raise DependencyError(
                "document layout extraction requires its optional parser extra",
                dependency="document-layout-parser",
                extra="documents",
                details={"format": kind.value},
            ) from error
        except Exception as error:
            logger.debug(
                "refusing a layout its extractor could not decode",
                exc_info=True,
            )
            raise DocumentError(
                "document layout extractor could not decode the source",
                "layout_parse_error",
                {"document_id": identifier, "format": kind.value},
            ) from error
        if layout is not None and not isinstance(layout, Layout):
            logger.debug("refusing a layout extractor result of the wrong type")
            raise DocumentError(
                "document layout extractor returned an invalid contract",
                "layout_invalid_result",
                {"document_id": identifier},
            )
        return layout


class Reader(Parsers):
    """Reads UTF-8 text, Markdown, and optionally injected PDF pages.

    Attributes:
        limit: Largest encoded source size accepted.
        pdf: Optional callable that returns page text from PDF bytes.
        reader: Optional callable that returns layout evidence.
    """

    def __init__(
        self,
        limit: int = 10_000_000,
        pdf: Paginator | None = None,
        reader: Extractor | None = None,
    ) -> None:
        """Initializes a bounded document reader.

        Args:
            limit: Maximum encoded source size accepted by the reader.
            pdf: Optional callable supplied by a PDF extra. It receives
                PDF bytes and returns page text in page order.
            reader: Optional caller-owned extractor. It receives raw
                bytes, the stable document ID, and the resolved format, and
                returns layout/OCR/table provenance or ``None``.

        Raises:
            InputError: If ``limit`` is not positive.
        """
        if limit < 1:
            raise errors.InputError("limit must be positive")
        self.limit = limit
        self.pdf = pdf
        self.reader = reader

    def slurp(self, path: pathlib.Path) -> bytes:
        """Reads a document file within the size limit.

        Args:
            path: The document file.

        Returns:
            The file's bytes.

        Raises:
            DocumentError: If the file is larger than ``limit``.
        """
        size = path.stat().st_size
        if size > self.limit:
            logger.debug(
                "refusing a document of %d bytes over the limit of %d",
                size,
                self.limit,
            )
            raise DocumentError(
                "document exceeds the configured size limit",
                "size_limit",
                {
                    "actual_bytes": size,
                    "max_bytes": self.limit,
                    "source": str(path),
                },
            )
        return path.read_bytes()

    def sniff(
        self,
        source: str | pathlib.Path,
        kind: Format | str | None = None,
    ) -> Format:
        """Resolves a format from an explicit value or a path suffix.

        Args:
            source: Path whose suffix is used when no format is given.
            kind: Explicit format, as the enum or its value.

        Returns:
            The explicit format when given; otherwise markdown for ``.md``
            and ``.markdown``, pdf for ``.pdf`` and text for ``.txt``,
            ``.text`` or no suffix.

        Raises:
            DocumentError: If no format is given and the suffix is
                not recognised. An explicit value that is not a known format
                raises ValueError from the enum.
        """
        if kind is not None:
            return Format(kind)
        suffix = pathlib.Path(source).suffix.lower()
        named = Format.of(suffix)
        if named is not None:
            return named
        logger.debug("refusing the unsupported document suffix %r", suffix)
        raise DocumentError(
            f"unsupported document suffix '{suffix}'",
            "unsupported_format",
            {"suffix": suffix},
        )

    def load(
        self,
        source: Source,
        identifier: str | None = None,
        kind: Format | str | None = None,
        label: str | float | bool | None = None,
        layout: Layout | None = None,
    ) -> Sample:
        """Loads one document and validates its source bytes and content.

        Args:
            source: A local path or already-acquired bytes.
            identifier: Stable document identity. Bytes receive a
                digest-based identity when omitted; paths receive their file
                name.
            kind: Explicit format. Bytes default to text; for a path it is
                inferred from the suffix when omitted.
            label: Optional task label carried without interpretation.
            layout: Optional caller-owned OCR, layout, and table evidence.

        Returns:
            An immutable decoded document sample. A PDF without a supplied
            reader raises DependencyError from `extract`.

        Raises:
            DocumentError: If a path is not an existing file, the
                size exceeds ``limit``, the suffix is not recognised, or
                the bytes or content are invalid.
        """
        path: pathlib.Path | None = None
        if isinstance(source, bytes):
            data = source
            resolved = Format(kind or Format.TEXT)
            uri = "memory://"
        else:
            path = pathlib.Path(source)
            if not path.exists() or not path.is_file():
                logger.debug("refusing a document path that is not a file")
                raise DocumentError(
                    f"document not found: {path}",
                    "source_not_found",
                    {"source": str(path)},
                )
            resolved = self.sniff(path, kind)
            data = self.slurp(path)
            uri = path.resolve().as_uri()

        if len(data) > self.limit:
            logger.debug(
                "refusing a document of %d bytes over the limit of %d",
                len(data),
                self.limit,
            )
            raise DocumentError(
                "document exceeds the configured size limit",
                "size_limit",
                {"actual_bytes": len(data), "max_bytes": self.limit},
            )
        name = identifier or self.fingerprint(data, path)
        if resolved is Format.PDF:
            content = self.extract(data)
        else:
            content = self.unicode(data, name)
        if layout is None and self.reader is not None:
            layout = self.overlay(data, name, resolved)
        logger.debug(
            "loaded a %s document of %d bytes", resolved.value, len(data)
        )
        return Sample(
            identifier=name,
            content=content,
            format=resolved,
            uri=uri,
            digest=hashlib.sha256(data).hexdigest(),
            label=label,
            layout=layout,
        )

    def unicode(self, data: bytes, identifier: str) -> str:
        """Decodes strict UTF-8 and reports the first malformed byte range.

        Args:
            data: The encoded source.
            identifier: Identity recorded in the error context.

        Returns:
            The decoded text.

        Raises:
            DocumentError: If the bytes are not valid UTF-8; the
                context holds the start and end offsets of the first
                malformed byte run.
        """
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError as error:
            logger.debug(
                "refusing a document that is not valid UTF-8 at bytes %d-%d",
                error.start,
                error.end,
                exc_info=True,
            )
            raise DocumentError(
                "document is not valid UTF-8",
                "invalid_encoding",
                {
                    "document_id": identifier,
                    "encoding": "utf-8",
                    "start": error.start,
                    "end": error.end,
                },
            ) from error
        return content

    def fingerprint(self, data: bytes, path: pathlib.Path | None) -> str:
        """Returns a deterministic fallback identity for an unlabelled source.

        The identity is stable for the same path name or source bytes.

        Args:
            data: The raw source bytes.
            path: Path of the source, or None for in-memory bytes.

        Returns:
            The file name of ``path``, or ``document-`` followed by the first
            16 hex digits of the SHA-256 of the bytes.
        """
        if path is not None:
            return path.name
        return f"document-{hashlib.sha256(data).hexdigest()[:16]}"
