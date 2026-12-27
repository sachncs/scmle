"""Connector for tabular local files."""

import hashlib
import logging
import pathlib
from urllib.parse import urlsplit
from urllib.request import url2pathname

from scmle.contracts import errors
from scmle.data.readers import tabular
from scmle.data.readers.connectors import adapter
from scmle.data.readers.connectors import failure
from scmle.data.readers.connectors import layout
from scmle.data.readers.connectors import locator

logger = logging.getLogger(__name__)


class Filesystem(adapter.Adapter):
    """Connector for tabular local paths and ``file://`` URIs.

    Attributes:
        path: Absolute resolved path of the local file.
    """

    schemes = ("", "file")

    def __init__(
        self,
        source_uri: str | pathlib.Path,
        retry_budget: failure.Retries | None = None,
    ) -> None:
        """Initializes a local-file connector.

        Args:
            source_uri: A local path or ``file://`` URI.
            retry_budget: Per-operation retry policy.

        Raises:
            SchemeError: If the scheme is neither empty nor
                ``file``, or a ``file`` URI names a host other than
                ``localhost``.
        """
        value = str(source_uri).strip()
        parsed = urlsplit(value)
        scheme = (
            ""
            if len(parsed.scheme) == 1 and value[1:2] == ":"
            else parsed.scheme
        )
        if scheme.lower() not in self.schemes:
            raise failure.SchemeError(value, scheme.lower(), self.schemes)
        if scheme:
            if parsed.netloc not in ("", "localhost"):
                raise failure.SchemeError(
                    value, parsed.scheme.lower(), ("file",)
                )
            path = pathlib.Path(url2pathname(parsed.path))
        else:
            path = pathlib.Path(value)
        self.path = path.expanduser().resolve(strict=False)
        super().__init__(self.path, retry_budget)

    def schema(self) -> layout.Columns:
        """Reads the local file and describes its schema.

        Read failures are retried and then surface as `RetryError`.

        Returns:
            The schema of the parsed file.
        """
        frame = self.budget.persevere(
            lambda: tabular.Loader().load(self.path), "schema", self.uri
        )
        return layout.Columns.infer(frame)

    def digest(self, chunk: int = 1024 * 1024) -> str:
        """Hashes the local source file without loading all of it at once.

        Args:
            chunk: Number of bytes read at a time.

        Returns:
            The SHA-256 hex digest of the file's bytes.

        Raises:
            ValueError: If `chunk` is less than 1.
        """
        if chunk < 1:
            raise errors.InputError("chunk_bytes must be positive")
        digest = hashlib.sha256()
        with self.path.open("rb") as opened:
            while block := opened.read(chunk):
                digest.update(block)
        return digest.hexdigest()

    def read(
        self, checkpoint: locator.Bookmark | None = None, limit: int = 1_000
    ) -> layout.Page:
        """Reads a bounded local-file batch from an offset checkpoint.

        The whole file is parsed on every call. The file is hashed before
        and after parsing, and the checkpoint is bound to that digest.
        A non-positive `limit` raises ``ValueError``; a checkpoint bound to
        a different source raises ``CheckpointError``
        (``checkpoint_mismatch``); a file that changed while being read or
        since the checkpoint was created raises ``ConnectorError``
        (``source_snapshot_changed``).

        Args:
            checkpoint: Row-offset checkpoint to resume from; None starts
                at row 0.
            limit: Maximum number of rows to return; must be positive.

        Returns:
            The rows from the checkpoint offset, the schema, a checkpoint
            advanced by the rows returned, whether rows remain, and the
            file's content digest.
        """
        self.validate(limit)
        value = self.rebind(checkpoint)
        return self.budget.persevere(
            lambda: self.fetch(value, limit), "read_rows", self.uri
        )

    def fetch(self, checkpoint: locator.Bookmark, limit: int) -> layout.Page:
        """Performs one non-retried local-file read.

        Args:
            checkpoint: Bound checkpoint to resume from.
            limit: Maximum number of rows to return.

        Returns:
            The batch from the checkpoint offset with the file's digest.

        Raises:
            ConnectorError: ``source_snapshot_changed`` if the file changed
                while it was read or since the checkpoint was created.
        """
        initial = self.digest()
        frame = tabular.Loader().load(self.path)
        observed = self.digest()
        if initial != observed:
            logger.debug("local file changed while it was being read")
            raise failure.ConnectorError(
                "source_snapshot_changed",
                "local file content changed while it was being read",
                self.uri,
                {
                    "initial_content_sha256": initial,
                    "observed_content_sha256": observed,
                },
            )
        try:
            sealed = checkpoint.seal(observed)
        except ValueError as error:
            logger.debug(
                "local file changed since the checkpoint", exc_info=True
            )
            raise failure.ConnectorError(
                "source_snapshot_changed",
                "local file content changed since the checkpoint was created",
                self.uri,
                {
                    "checkpoint_content_sha256": checkpoint.digest,
                    "observed_content_sha256": observed,
                },
            ) from error
        schema = layout.Columns.infer(frame)
        start = sealed.offset
        logger.debug("reading local file rows from offset %d", start)
        selected = frame.iloc[start : start + limit]
        rows = tuple(selected.itertuples(index=False, name=None))
        next_checkpoint = sealed.advance(len(rows))
        return layout.Page(
            schema=schema,
            rows=rows,
            checkpoint=next_checkpoint,
            more=start + len(rows) < len(frame),
            digest=observed,
        )
