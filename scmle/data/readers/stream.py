"""Delimited text read a bounded number of records at a time.

`Csv.load` decodes and parses a whole file; `Chunks.frames` reads the same
file record by record, so memory holds one chunk however large the file is. The
encoding and the delimiter come from the first `HEAD` bytes by the rules
`delimited` applies to a whole file, and each chunk is parsed by
`delimited.Delimited.parse`, so a chunk reads as the same rows would as a
file of their own: a column's type is chosen per chunk.
"""

import bz2
import codecs
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
import contextlib
import csv
import dataclasses
import gzip
import io
import logging
import lzma
import pathlib
from typing import Any
from typing import IO
import zipfile

import pandas

from scmle.contracts import errors
from scmle.data.readers import delimited

logger = logging.getLogger(__name__)

# Bytes read to detect the encoding and the delimiter: enough for the header
# and a few thousand characters of records, the same evidence a person
# opening the file sees, and small beside any chunk.
HEAD = 64 * 1024
# Decompressing readers by suffix; each returns a binary file object.
OPENERS: dict[str, Callable[[pathlib.Path], Any]] = {
    ".gz": gzip.GzipFile,
    ".bz2": bz2.BZ2File,
    ".xz": lzma.LZMAFile,
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Chunks:
    """A delimited file read a bounded number of records at a time.

    Attributes:
        path: Existing delimited file: plain, gzip, bzip2, xz or a
            single-member zip.
        rows: Records per chunk.
        delimiter: Field separator; detected from the header when None.
        encoding: Codec name; detected from the first bytes when None.
    """

    path: pathlib.Path
    rows: int
    delimiter: str | None = None
    encoding: str | None = None

    @contextlib.contextmanager
    def opened(self) -> Generator[IO[bytes], None, None]:
        """Opens the file's bytes, decompressing them by its suffix as read.

        Yields:
            A binary stream of the uncompressed bytes.

        Raises:
            InputError: If a zip archive does not hold exactly one file.
        """
        suffix = self.path.suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(self.path) as archive:
                names = [n for n in archive.namelist() if not n.endswith("/")]
                if len(names) != 1:
                    logger.debug("a zip archive holds %d files", len(names))
                    raise errors.InputError(
                        f"a zip archive must hold one file, found {len(names)}"
                    )
                with archive.open(names[0]) as handle:
                    yield handle
            return
        opener = OPENERS.get(suffix)
        if opener is None:
            with self.path.open("rb") as handle:
                yield handle
            return
        with opener(self.path) as handle:
            yield handle

    def detect(self, head: bytes) -> str:
        """Chooses the codec of the file from its first bytes.

        Args:
            head: The first bytes of the file, possibly cut inside a
                character.

        Returns:
            The codec name: the stated `encoding`, the byte-order mark's,
            UTF-8, or cp1252 when the bytes are not UTF-8 and read as
            plausible text.

        Raises:
            InputError: If no detected encoding reads the bytes plausibly.
        """
        if self.encoding is not None:
            return self.encoding
        for mark, name in delimited.MARKS:
            if head.startswith(mark):
                return name
        try:
            codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
        except UnicodeDecodeError:
            # handled: not UTF-8; `Payload.decode` decides cp1252 or refuses
            pass
        else:
            if b"\x00" not in head:
                return "utf-8"
        delimited.Payload(data=head).decode()
        return delimited.LEGACY

    def frames(self) -> Iterator[pandas.DataFrame]:
        """Reads the file `rows` records at a time.

        Yields:
            One table per chunk of at most `rows` records, blank lines
            skipped.

        Raises:
            InputError: If `rows` is not positive, the file cannot be decoded,
                its delimiter is ambiguous, it has duplicate headers or ragged
                records, or a column of a chunk has no exact reading.
        """
        if self.rows < 1:
            logger.debug("rows per chunk is %d, not positive", self.rows)
            raise errors.InputError("rows per chunk must be positive")
        with self.opened() as handle:
            head = handle.read(HEAD)
        codec = self.detect(head)
        sample = codecs.getincrementaldecoder(codec)(errors="replace").decode(
            head
        )
        separator = (
            self.delimiter or delimited.Delimited.sniff(sample).delimiter
        )
        logger.debug("reading chunks of %d records as %s", self.rows, codec)
        try:
            with self.opened() as handle:
                text = io.TextIOWrapper(handle, encoding=codec, newline="")
                yield from self.split(csv.reader(text, delimiter=separator))
        except UnicodeDecodeError as error:
            logger.debug("the file does not decode as %s", codec, exc_info=True)
            raise errors.InputError(
                f"cannot decode as {codec}: {error}; state the encoding"
            ) from error
        except csv.Error as error:
            logger.debug("the file is malformed delimited text", exc_info=True)
            raise errors.InputError(
                f"malformed delimited text: {error}"
            ) from error

    def split(self, reader: Iterator[list[str]]) -> Iterator[pandas.DataFrame]:
        """Groups the records of a csv reader into parsed chunks of `rows`.

        Args:
            reader: A csv reader positioned before the header.

        Yields:
            One parsed table per chunk.

        Raises:
            InputError: If a header name repeats or a record's width differs
                from the header's.
        """
        header = next(reader, None)
        if header is None:
            return
        separator = getattr(getattr(reader, "dialect", None), "delimiter", ",")
        delimited.Delimited(
            text=self.render(header, [], separator), delimiter=separator
        ).check()
        batch: list[list[str]] = []
        for record in reader:
            if not record:
                continue
            if len(record) != len(header):
                line = getattr(reader, "line_num", 0)
                logger.debug(
                    "line %d has %d fields, the header %d",
                    line,
                    len(record),
                    len(header),
                )
                raise errors.InputError(
                    f"line {line} has {len(record)} fields, the header "
                    f"{len(header)}"
                )
            batch.append(record)
            if len(batch) == self.rows:
                yield delimited.Delimited(
                    text=self.render(header, batch, separator),
                    delimiter=separator,
                ).parse()
                batch = []
        if batch:
            yield delimited.Delimited(
                text=self.render(header, batch, separator), delimiter=separator
            ).parse()

    @staticmethod
    def render(
        header: list[str], batch: list[list[str]], separator: str
    ) -> str:
        """Writes a header and records back as delimited text.

        Args:
            header: The header fields.
            batch: The records.
            separator: Field separator.

        Returns:
            The text, quoted where a field needs it.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=separator, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(batch)
        return buffer.getvalue()
