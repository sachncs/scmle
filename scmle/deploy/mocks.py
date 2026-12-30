"""Mock services for the local environment: an object store and a metrics sink.

They exist so the local demo exercises the same moves a real deployment makes
(upload an artifact and read it back by digest, ship metrics somewhere else)
with no cloud account. They are not a hosted object store or metrics backend: no
authentication, no multipart, no retention. Everything is in the standard
library and bound to a port chosen by the caller.

    python -m scmle.deploy.mocks object-store --root /data --port 9000
    python -m scmle.deploy.mocks metrics-sink --file metrics.jsonl --port 9100
"""

import abc
import argparse
import dataclasses
from http import server
import json
import logging
import pathlib
import sys
import threading
import time
from typing import Any
from typing import ClassVar
import urllib.request

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import observability
from scmle.deploy import provenance

logger = logging.getLogger(__name__)

MAX_OBJECT_BYTES = 256 * 1024 * 1024
MAX_METRICS_BYTES = 1024 * 1024
MINIMUM_KEY_PARTS = 2  # an object path is a bucket and at least a key
DIGEST_HEADER = "X-Content-SHA256"


class Stub(abc.ABC):
    """A background HTTP server with a lifecycle.

    Attributes:
        host: Interface to bind.
        port: Port to bind; 0 lets the system choose.
        httpd: The running server, or None when stopped.
        thread: The serving thread, or None when stopped.
        name: The service's command-line name.
        known: Every registered service by name.
    """

    name: ClassVar[str] = ""
    known: ClassVar[dict[str, type["Stub"]]] = {}

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a concrete service under its command-line name.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        if cls.name:
            Stub.known[cls.name] = cls

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        """Remembers where to bind; nothing listens until `start`.

        Args:
            host: Interface to bind.
            port: Port to bind; 0 lets the system choose.
        """
        self.host = host
        self.port = port
        self.httpd: server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    @classmethod
    @abc.abstractmethod
    def options(cls, parser: argparse.ArgumentParser) -> None:
        """Adds the service's own command-line arguments.

        Args:
            parser: The service's subcommand parser.
        """

    @classmethod
    @abc.abstractmethod
    def build(cls, options: argparse.Namespace) -> "Stub":
        """Builds the service from its parsed arguments.

        Args:
            options: The parsed arguments.

        Returns:
            The service, not yet started.
        """

    @abc.abstractmethod
    def handler(self) -> type[server.BaseHTTPRequestHandler]:
        """Builds the request handler class.

        Returns:
            The handler class the server uses for every request.
        """

    @property
    def address(self) -> str:
        """The base URL of the running server.

        Raises:
            ScmleError: If the server is not running.
        """
        if self.httpd is None:
            raise errors.ScmleError("server is not running")
        return f"http://{self.host}:{self.httpd.server_address[1]}"

    def start(self) -> None:
        """Binds and serves in a daemon thread.

        Raises:
            ScmleError: If the server is already running.
        """
        if self.httpd is not None:
            raise errors.ScmleError("server is already running")
        self.httpd = server.ThreadingHTTPServer(
            (self.host, self.port), self.handler()
        )
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True
        )
        self.thread.start()

    def stop(self) -> None:
        """Stops the server and joins its thread."""
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.httpd = self.thread = None


class Handler(server.BaseHTTPRequestHandler):
    """Serves the object store's requests.

    Attributes:
        store: The object store served; `Depot.handler` sets it on a
            subclass.
    """

    store: ClassVar["Depot"]

    @staticmethod
    def sanitize(raw: str) -> pathlib.PurePosixPath:
        """Validates an object path of the form `bucket/key...`.

        Args:
            raw: Request path, optionally with a query string.

        Returns:
            The path without the query string and leading slashes, with at
            least a bucket and a key component.

        Raises:
            InputError: If the path escapes the store or lacks a bucket and
                key.
        """
        path = pathlib.PurePosixPath(raw.split("?", 1)[0].lstrip("/"))
        if len(path.parts) < MINIMUM_KEY_PARTS or any(
            part in {"", ".", ".."} or "\\" in part for part in path.parts
        ):
            logger.debug("refused an object path outside the store")
            raise errors.InputError("path must be /<bucket>/<key> without '..'")
        return path

    def reply(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        """Sends a response.

        Args:
            status: HTTP status code.
            body: Response body; omitted from the wire for HEAD
                requests.
            headers: Extra response headers.
        """
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def problem(self, status: int, message: str) -> None:
        """Sends a JSON error response.

        Args:
            status: HTTP status code.
            message: Text placed under `error` in the body.
        """
        body = json.dumps({"error": message}).encode()
        self.reply(status, body, {"Content-Type": "application/json"})

    def target(self) -> pathlib.Path | None:
        """Maps the request path to a file under the store root.

        Returns:
            The file path, or None after a 400 response when the path is
            not a valid `/<bucket>/<key>`.
        """
        try:
            relative = self.sanitize(self.path)
        except ValueError as error:
            # handled: 400 response sent; None documented
            self.problem(400, str(error))
            return None
        return self.store.root.joinpath(*relative.parts)

    def do_PUT(self) -> None:
        """Stores the request body if its size and digest are allowed.

        The stored bytes are written atomically and the response carries
        their SHA-256 as the `ETag`.
        """
        path = self.target()
        if path is None:
            return
        length = int(self.headers.get("Content-Length", "-1"))
        if length < 0 or length > MAX_OBJECT_BYTES:
            self.problem(413, "object size not allowed")
            return
        body = self.rfile.read(length)
        digest = provenance.Digest.of(body)
        claimed = self.headers.get(DIGEST_HEADER)
        if claimed is not None and claimed != digest:
            self.problem(400, "content digest mismatch")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        durability.disk.write(path, body)
        self.reply(200, b"", {"ETag": digest})

    def do_GET(self) -> None:
        """Serves `/healthz`, a listing (`?list`) or one object."""
        if self.path == "/healthz":
            self.reply(200, b"ok", {"Content-Type": "text/plain"})
            return
        if "?list" in self.path:
            prefix = self.path.split("?", 1)[0].strip("/")
            base = self.store.root / prefix
            entries = [
                {
                    "key": p.relative_to(self.store.root).as_posix(),
                    "etag": provenance.Digest.file(p),
                    "size": p.stat().st_size,
                }
                for p in sorted(base.rglob("*"))
                if p.is_file()
            ]
            body = json.dumps({"objects": entries}).encode()
            self.reply(200, body, {"Content-Type": "application/json"})
            return
        path = self.target()
        if path is None:
            return
        if not path.is_file():
            self.problem(404, "no such object")
            return
        body = path.read_bytes()
        self.reply(
            200,
            body,
            {
                "ETag": provenance.Digest.of(body),
                "Content-Type": "application/octet-stream",
            },
        )

    def do_HEAD(self) -> None:
        """Answers like GET, without a body."""
        self.do_GET()

    def log_message(
        self,
        format: str,  # noqa: A002 -- BaseHTTPRequestHandler.log_message name
        *args: Any,
    ) -> None:
        """Silences per-request logging.

        Args:
            format: Log message format; ignored.
            *args: Format arguments; ignored.
        """


class Depot(Stub):
    """PUT, GET, HEAD and list over `/<bucket>/<key>`, with SHA-256 etags.

    Attributes:
        root: Directory under which objects are stored.
    """

    name = "object-store"

    def __init__(
        self, root: str | pathlib.Path, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        """Stores objects under `root`.

        Args:
            root: Directory for the objects; created as needed.
            host: Interface to bind.
            port: Port to bind; 0 lets the system choose.
        """
        super().__init__(host, port)
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def options(cls, parser: argparse.ArgumentParser) -> None:
        """Adds `--root`.

        Args:
            parser: The service's subcommand parser.
        """
        parser.add_argument("--root", required=True)

    @classmethod
    def build(cls, options: argparse.Namespace) -> "Depot":
        """Builds the object store from its parsed arguments.

        Args:
            options: The parsed arguments.

        Returns:
            The object store, not yet started.
        """
        return cls(options.root, options.host, options.port)

    def handler(self) -> type[server.BaseHTTPRequestHandler]:
        """Builds the request handler bound to this store.

        Returns:
            The handler class.
        """

        class Responder(Handler):
            """The responder bound to this object store."""

            store = self

        return Responder


class Sink(server.BaseHTTPRequestHandler):
    """Serves the metrics sink's requests.

    Attributes:
        sink: The metrics sink served; `Collector.handler` sets it on a
            subclass.
    """

    sink: ClassVar["Collector"]

    def reply(self, status: int, payload: dict[str, Any]) -> None:
        """Sends a JSON response.

        Args:
            status: HTTP status code.
            payload: Object sent as the body.
        """
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Serves `/healthz` and `/metrics`."""
        if self.path == "/healthz":
            self.reply(200, {"status": "ok"})
        elif self.path == "/metrics":
            stored = self.sink.samples()
            self.reply(200, {"count": len(stored), "samples": stored})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Validates and stores the samples posted to `/metrics`.

        The body is one sample or a list. Any invalid sample rejects the
        whole request with 400 and nothing is stored; the response
        reports how many were accepted.
        """
        if self.path != "/metrics":
            self.reply(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "-1"))
        if length < 0 or length > MAX_METRICS_BYTES:
            self.reply(413, {"error": "payload size not allowed"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            batch = payload if isinstance(payload, list) else [payload]
            samples = [
                observability.Sample.decode(item).encode() for item in batch
            ]
        except (ValueError, KeyError, TypeError) as error:
            # handled: 400 response with error
            self.reply(400, {"error": f"invalid sample: {error}"})
            return
        with (
            self.sink.lock,
            self.sink.file.open("a", encoding="utf-8", newline="\n") as handle,
        ):
            for sample in samples:
                handle.write(json.dumps(sample) + "\n")
        self.reply(200, {"accepted": len(samples)})

    def log_message(
        self,
        format: str,  # noqa: A002 -- BaseHTTPRequestHandler.log_message name
        *args: Any,
    ) -> None:
        """Silences per-request logging.

        Args:
            format: Log message format; ignored.
            *args: Format arguments; ignored.
        """


class Collector(Stub):
    """Accepts metric samples on POST /metrics and replays them on GET.

    Attributes:
        file: JSON-lines file the samples are appended to.
        lock: Guards reads and appends of the file.
    """

    name = "metrics-sink"

    def __init__(
        self, file: str | pathlib.Path, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        """Appends validated samples to `file` (JSON lines).

        Args:
            file: JSON-lines file for the samples; its directory is created.
            host: Interface to bind.
            port: Port to bind; 0 lets the system choose.
        """
        super().__init__(host, port)
        self.file = pathlib.Path(file)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    @classmethod
    def options(cls, parser: argparse.ArgumentParser) -> None:
        """Adds `--file`.

        Args:
            parser: The service's subcommand parser.
        """
        parser.add_argument("--file", required=True)

    @classmethod
    def build(cls, options: argparse.Namespace) -> "Collector":
        """Builds the metrics sink from its parsed arguments.

        Args:
            options: The parsed arguments.

        Returns:
            The metrics sink, not yet started.
        """
        return cls(options.file, options.host, options.port)

    def samples(self) -> list[dict[str, Any]]:
        """Reads every stored sample.

        Returns:
            The samples in the order they were stored; empty if there are none.
        """
        with self.lock:
            if not self.file.exists():
                return []
            return [
                json.loads(line)
                for line in self.file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    def handler(self) -> type[server.BaseHTTPRequestHandler]:
        """Builds the request handler bound to this sink.

        Returns:
            The handler class.
        """

        class Responder(Sink):
            """The responder bound to this metrics sink."""

            sink = self

        return Responder


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Remote:
    """A client of a mock object store or metrics sink.

    Attributes:
        base: Base URL of the service.
        timeout: Seconds to wait for each request.
    """

    base: str
    timeout: float = 30.0

    def address(self, path: str) -> str:
        """Joins the base URL and a path.

        Args:
            path: The path under the base URL.

        Returns:
            The full URL.
        """
        return f"{self.base.rstrip('/')}/{path.lstrip('/')}"

    def deposit(self, path: str, data: bytes) -> str:
        """Uploads `data` to `base/path`.

        Args:
            path: Object path, `<bucket>/<key>`.
            data: Object bytes.

        Returns:
            The etag the store computed (the SHA-256 digest of the bytes).

        Raises:
            ArtifactError: If the store's digest differs from the local one.
        """
        local = provenance.Digest.of(data)
        request = urllib.request.Request(  # noqa: S310 -- the mock endpoint is an http URL from the caller
            self.address(path), data, {DIGEST_HEADER: local}, method="PUT"
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310 -- the mock endpoint is an http URL from the caller  # nosec B310
            etag = str(reply.headers.get("ETag"))
        if etag != local:
            raise errors.ArtifactError("object store stored different bytes")
        return etag

    def download(self, path: str, expected: str | None = None) -> bytes:
        """Downloads `base/path`, refusing bytes whose digest is not `expected`.

        Args:
            path: Object path, `<bucket>/<key>`.
            expected: Digest the bytes must have, or None to check only
                against the store's etag.

        Returns:
            The object bytes.

        Raises:
            ArtifactError: If the digest differs from `expected` or the
                store's etag.
        """
        address = self.address(path)
        with urllib.request.urlopen(address, timeout=self.timeout) as reply:  # noqa: S310 -- the mock endpoint is an http URL from the caller  # nosec B310
            body: bytes = reply.read()
            etag = reply.headers.get("ETag")
        actual = provenance.Digest.of(body)
        if actual != etag or (expected is not None and actual != expected):
            raise errors.ArtifactError(f"{path} does not match its digest")
        return body

    def transmit(self, samples: list[observability.Sample]) -> int:
        """Sends samples to a sink.

        Args:
            samples: The samples to send.

        Returns:
            How many samples the sink accepted.
        """
        request = urllib.request.Request(  # noqa: S310 -- the mock endpoint is an http URL from the caller
            self.address("metrics"),
            json.dumps([sample.encode() for sample in samples]).encode(),
            {"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310 -- the mock endpoint is an http URL from the caller  # nosec B310
            return int(json.loads(reply.read())["accepted"])


class Command:
    """The `python -m scmle.deploy.mocks` command line."""

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        """The command line's parser.

        Returns:
            A parser with one subcommand per registered `Stub`.
        """
        found = argparse.ArgumentParser(
            description=__doc__.split("\n\n")[0]  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        )
        actions = found.add_subparsers(dest="service", required=True)
        for name, kind in Stub.known.items():
            action = actions.add_parser(name)
            kind.options(action)
            action.add_argument("--host", default="127.0.0.1")
            action.add_argument("--port", type=int, required=True)
        return found

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Runs one mock service until interrupted.

        Args:
            arguments: Command-line arguments; None reads `sys.argv`.

        Returns:
            0 after the service is stopped by a keyboard interrupt.
        """
        options = cls.parser().parse_args(arguments)
        service = Stub.known[options.service].build(options)
        service.start()
        logger.info("started one mock service")
        sys.stdout.write(f"{options.service} listening on {service.address}\n")
        sys.stdout.flush()
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            # handled: Ctrl-C stops service cleanly (CLI)
            service.stop()
        return 0


if __name__ == "__main__":
    raise SystemExit(Command.main())
