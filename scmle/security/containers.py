"""Containers opened, never executed, when an artifact is searched for leaks.

`Reader.blobs` yields a file's bytes and every blob opened out of them:
zlib, gzip, bz2 and xz streams are decompressed, scmle envelopes unwrapped,
zip members read, and Parquet and SQLite tables read as text. Each opened
blob is offered to every reader again, down to `DEPTH`, so a compressed
envelope payload is opened too. Pickles are never unpickled
(`scmle.security.leaks` searches their bytes).
"""

import abc
import bz2
from collections.abc import Iterator
import gzip
import inspect
import io
import json
import logging
import lzma
import pathlib
import sqlite3
import tempfile
from typing import Any
from typing import ClassVar
import zipfile
import zlib

import pyarrow
import pyarrow.parquet

logger = logging.getLogger(__name__)

# Opened containers nest at most this deep, and decompress to at most this
# many bytes each, so a decompression bomb cannot exhaust the scan.
DEPTH = 4
LIMIT = 1 << 30
ENVELOPE = b"SCMLE-ENVELOPE 1\n"


class Reader(abc.ABC):
    """Opens one kind of container and yields the blobs inside it.

    Each reader names the leading bytes it recognises (`magic`) and how to
    `open` the container.

    Every concrete subclass registers one instance of itself in `members`.

    Attributes:
        members: One instance of each concrete reader, in definition order.
        magic: The leading bytes of the containers this reader opens.
    """

    members: ClassVar[list["Reader"]] = []
    magic: tuple[bytes, ...] = ()

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers an instance of each concrete reader.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        if not inspect.isabstract(cls):
            Reader.members.append(cls())

    @classmethod
    def blobs(cls, data: bytes, depth: int = 0) -> Iterator[bytes]:
        """The bytes themselves and everything opened out of them.

        An envelope's payload, and a joblib file, may be compressed, so every
        opened blob is offered to every reader again, down to `DEPTH`.

        Args:
            data: A file's bytes.
            depth: How deep in nested containers `data` is.

        Yields:
            `data`, then each blob opened from it.
        """
        yield data
        if depth >= DEPTH:
            return
        for reader in cls.members:
            if reader.accepts(data):
                for inner in reader.open(data):
                    yield from cls.blobs(inner, depth + 1)

    def accepts(self, data: bytes) -> bool:
        """Whether `data` starts with one of this reader's magic numbers.

        Args:
            data: The bytes.

        Returns:
            True when this reader can open them.
        """
        return bool(self.magic) and data.startswith(self.magic)

    @abc.abstractmethod
    def open(self, data: bytes) -> Iterator[bytes]:
        """The blobs inside the container.

        Args:
            data: The container's bytes.

        Yields:
            Each blob, to be searched and opened in turn.
        """


class Stream(Reader):
    """A compressed stream; a subclass per compression format."""

    def open(self, data: bytes) -> Iterator[bytes]:
        """Decompresses the stream, at most `LIMIT` bytes.

        Args:
            data: The compressed bytes.

        Yields:
            The decompressed bytes; nothing when they do not decompress.
        """
        try:
            opened = self.inflate(data)
        except (OSError, EOFError, zlib.error, lzma.LZMAError):
            # handled: not a stream after all; the raw bytes were searched
            return
        yield opened

    @abc.abstractmethod
    def inflate(self, data: bytes) -> bytes:
        """Decompresses at most `LIMIT` bytes.

        Args:
            data: The compressed bytes.

        Returns:
            The decompressed bytes.

        Raises:
            OSError: If the bytes are not this format.
        """


class Zlib(Stream):
    """A zlib stream (joblib's default compression)."""

    magic = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")

    def inflate(self, data: bytes) -> bytes:
        """Decompresses at most `LIMIT` bytes of a zlib stream.

        Args:
            data: The compressed bytes.

        Returns:
            The decompressed bytes.
        """
        return zlib.decompressobj().decompress(data, LIMIT)


class Gzip(Stream):
    """A gzip stream."""

    magic = (b"\x1f\x8b",)

    def inflate(self, data: bytes) -> bytes:
        """Decompresses at most `LIMIT` bytes of a gzip stream.

        Args:
            data: The compressed bytes.

        Returns:
            The decompressed bytes.
        """
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            return stream.read(LIMIT)


class Bzip(Stream):
    """A bz2 stream."""

    magic = (b"BZh",)

    def inflate(self, data: bytes) -> bytes:
        """Decompresses at most `LIMIT` bytes of a bz2 stream.

        Args:
            data: The compressed bytes.

        Returns:
            The decompressed bytes.
        """
        return bz2.BZ2Decompressor().decompress(data, LIMIT)


class Xz(Stream):
    """An xz stream."""

    magic = (b"\xfd7zXZ\x00",)

    def inflate(self, data: bytes) -> bytes:
        """Decompresses at most `LIMIT` bytes of an xz stream.

        Args:
            data: The compressed bytes.

        Returns:
            The decompressed bytes.
        """
        return lzma.LZMADecompressor().decompress(data, LIMIT)


class Envelope(Reader):
    """An scmle envelope: a header line and a (pickled) payload."""

    magic = (ENVELOPE,)

    def open(self, data: bytes) -> Iterator[bytes]:
        """The payload after the header line.

        Args:
            data: The envelope.

        Yields:
            The payload bytes.
        """
        end = data.find(b"\n", len(ENVELOPE))
        if end >= 0:
            yield data[end + 1 :]


class Archive(Reader):
    """A zip archive; each member is a blob."""

    magic = (b"PK\x03\x04",)

    def open(self, data: bytes) -> Iterator[bytes]:
        """Each member of at most `LIMIT` bytes.

        Args:
            data: The archive.

        Yields:
            The bytes of each member.
        """
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = [
                    m for m in archive.infolist() if m.file_size <= LIMIT
                ]
                opened = [archive.read(m) for m in members]
        except (zipfile.BadZipFile, OSError):
            # handled: not a zip after all; the raw bytes were searched
            return
        yield from opened


class Parquet(Reader):
    """A Parquet table: column names and every value, as text."""

    magic = (b"PAR1",)

    def open(self, data: bytes) -> Iterator[bytes]:
        """The table as JSON, the column names first.

        Args:
            data: The Parquet file.

        Yields:
            The column names, then each row, as UTF-8 JSON.
        """
        try:
            table = pyarrow.parquet.read_table(io.BytesIO(data))
        except (OSError, pyarrow.ArrowException):
            # handled: unreadable; the raw bytes were searched
            return
        yield json.dumps(table.column_names).encode("utf-8")
        for row in table.to_pylist():
            yield json.dumps(row, default=str).encode("utf-8")


class Database(Reader):
    """A SQLite database: every row of every table, as text."""

    magic = (b"SQLite format 3\x00",)

    def open(self, data: bytes) -> Iterator[bytes]:
        """Every statement of the database's SQL dump.

        SQLite opens files only, so the bytes are copied to a temporary
        file, opened read-only and deleted.

        Args:
            data: The database.

        Yields:
            Each statement of the dump as UTF-8.
        """
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "copy.sqlite"
            path.write_bytes(data)
            try:
                connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    lines = list(connection.iterdump())
                finally:
                    connection.close()
            except sqlite3.Error:
                # handled: unreadable; the raw bytes were searched
                return
        for line in lines:
            yield line.encode("utf-8")
