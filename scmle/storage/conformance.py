"""One conformance suite for every object-store backend.

`Conformance.certify(store)` exercises the behaviour the `Depot` interface
promises and returns a report; the same method runs against the local
backend in the unit tests and against any other backend a user supplies.
Each check is a `Probe` subclass that works under a unique prefix, and the
suite removes what it wrote. A check passes by returning; it fails by
raising.
"""

import abc
from collections.abc import Callable
import contextlib
import dataclasses
import functools
import logging
import threading
import time
from typing import Any
from typing import ClassVar
import uuid

from scmle.contracts import errors
from scmle.storage import objectstore

logger = logging.getLogger(__name__)

BINARY = bytes(range(256)) * 4
LARGE_BYTES = 1024 * 1024
PAGE_OBJECTS = 25
RACERS = 8


class ConformanceError(errors.ScmleError):
    """A backend broke a promise of the interface."""

    category = "conformance"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """The outcome of one check.

    Attributes:
        name: Check name.
        passed: Whether it passed.
        detail: The failure, or empty.
        seconds: Wall time.
    """

    name: str
    passed: bool
    detail: str
    seconds: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Conformance:
    """All checks against one backend.

    Attributes:
        backend: Store scheme and location.
        results: One entry per check, in order.
    """

    backend: str
    results: tuple[Outcome, ...]

    @property
    def passed(self) -> bool:
        """Whether every check passed."""
        return all(result.passed for result in self.results)

    def encode(self) -> dict[str, Any]:
        """Converts the report to plain data.

        Returns:
            A dict with `backend`, `passed` and `checks`, the last a list
            with one dict per check holding the `Outcome` fields.
        """
        return {
            "backend": self.backend,
            "passed": self.passed,
            "checks": [dataclasses.asdict(r) for r in self.results],
        }

    @classmethod
    def certify(
        cls, store: objectstore.Depot, run: str | None = None
    ) -> "Conformance":
        """Runs every check against `store`.

        Args:
            store: The backend under test; it must be writable.
            run: Unique prefix for this run (random by default).

        Returns:
            The report; failed checks are in it, not raised.
        """
        run = run or uuid.uuid4().hex[:12]
        results = []
        for kind in Probe.registry:
            base = f"conformance-{run}/{kind.name}"
            started = time.monotonic()
            try:
                kind(store, base).run()
                outcome, detail = True, ""
            except Exception as error:  # noqa: BLE001 -- a failing check is reported in the result, not raised
                # handled: reported as failed check result with detail
                outcome, detail = False, f"{type(error).__name__}: {error}"
            finally:
                with contextlib.suppress(objectstore.StoreError):
                    for meta in store.catalog(base + "/"):
                        store.delete(meta.key)
            results.append(
                Outcome(
                    name=kind.name,
                    passed=outcome,
                    detail=detail,
                    seconds=round(time.monotonic() - started, 4),
                )
            )
        report = cls(
            backend=f"{store.scheme}:{store.location}", results=tuple(results)
        )
        logger.info(
            "conformance of %s: %d of %d checks passed",
            report.backend,
            sum(result.passed for result in results),
            len(results),
        )
        return report


class Race:
    """`RACERS` threads that start one write at the same moment.

    Attributes:
        operation: The write; it takes the racer's number.
        refused: The exception a losing racer must raise.
        outcomes: One entry per finished racer: `won`, `lost` or `failed`
            followed by the error.
        guard: Serialises appends to `outcomes`.
        start: Releases every racer at once.
    """

    def __init__(
        self, operation: Callable[[int], object], refused: type[Exception]
    ) -> None:
        """Initializes the race.

        Args:
            operation: The write; it takes the racer's number.
            refused: The exception a losing racer must raise.
        """
        self.operation = operation
        self.refused = refused
        self.outcomes: list[str] = []
        self.guard = threading.Lock()
        self.start = threading.Barrier(RACERS)

    def enter(self, index: int) -> None:
        """Races once and records the outcome.

        Args:
            index: Number of this racer, passed to the write.
        """
        self.start.wait()
        try:
            self.operation(index)
            result = "won"
        except self.refused:
            # handled: recorded as racer outcome 'lost'
            result = "lost"
        except Exception as error:  # noqa: BLE001 -- any backend failure is recorded as this racer's outcome
            # handled: recorded as failed racer outcome
            result = f"failed {type(error).__name__}: {error}"
        with self.guard:
            self.outcomes.append(result)

    def run(self) -> list[str]:
        """Starts every racer and waits for all of them.

        Returns:
            The outcomes, in the order the racers finished.
        """
        threads = [
            threading.Thread(target=self.enter, args=(n,))
            for n in range(RACERS)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return self.outcomes


class Probe(abc.ABC):
    """One check of the interface, against one backend, under one prefix.

    Every subclass registers itself; `Conformance.certify` runs them in the
    order they are defined.

    Attributes:
        registry: Every check, in the order they run.
        name: The check name the report shows.
        store: The backend under test.
        base: Key prefix reserved for this check.
    """

    registry: ClassVar[list[type["Probe"]]] = []
    name: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a check.

        Args:
            **kwargs: Passed on to the base class.
        """
        super().__init_subclass__(**kwargs)
        Probe.registry.append(cls)

    def __init__(self, store: objectstore.Depot, base: str) -> None:
        """Initializes the check.

        Args:
            store: The backend under test.
            base: Key prefix reserved for this check.
        """
        self.store = store
        self.base = base

    @staticmethod
    def require(condition: bool, message: str) -> None:
        """Fails the check unless `condition` holds.

        Args:
            condition: What the backend must satisfy.
            message: Describes the failure.

        Raises:
            ConformanceError: If `condition` is false.
        """
        if not condition:
            raise ConformanceError(message)

    @staticmethod
    def raises(
        expected: type[Exception], operation: Callable[[], object], message: str
    ) -> None:
        """Fails the check unless `operation` raises `expected`.

        Args:
            expected: The exception type the operation must raise.
            operation: Zero-argument callable to run.
            message: Describes the operation, for the failure text.

        Raises:
            ConformanceError: If the operation raises a different exception,
                or returns without raising.
        """
        try:
            operation()
        except expected:
            # handled: expected exception is the success condition
            return
        except Exception as error:
            raise ConformanceError(
                f"{message}: raised {type(error).__name__}"
            ) from error
        raise ConformanceError(f"{message}: nothing was raised")

    def race(
        self, operation: Callable[[int], object], refused: type[Exception]
    ) -> None:
        """Runs `RACERS` simultaneous writes; exactly one must win.

        Args:
            operation: The write; it takes the racer's number.
            refused: The exception a losing racer must raise.

        Raises:
            ConformanceError: If a racer fails with any other error, a
                racer does not finish, or the outcomes are not one winner
                and the rest refused.
        """
        outcomes = Race(operation, refused).run()
        broken = [item for item in outcomes if item.startswith("failed")]
        self.require(not broken, f"racers failed: {broken}")
        self.require(
            len(outcomes) == RACERS, f"only {len(outcomes)} racers finished"
        )
        self.require(
            outcomes.count("won") == 1, f"winners: {outcomes.count('won')}"
        )
        self.require(
            outcomes.count("lost") == RACERS - 1, "losers were not refused"
        )

    @abc.abstractmethod
    def run(self) -> None:
        """Runs the check; it passes by returning.

        Raises:
            ConformanceError: If the backend breaks the promise checked.
        """


class Retrieve(Probe):
    """Bytes come back unchanged with a correct hash and size."""

    name = "retrieve"

    def run(self) -> None:
        """Writes and reads back one object.

        Raises:
            ConformanceError: If the content, hash, size or key differs
                from what was written, or the modification time is missing.
        """
        data = b"hello object store"
        written = self.store.put(f"{self.base}/a.txt", data)
        content, meta = self.store.get(f"{self.base}/a.txt")
        self.require(content == data, "content differs")
        self.require(
            meta.sha256 == objectstore.Depot.checksum(data), "hash is wrong"
        )
        self.require(meta.size == len(data) == written.size, "size is wrong")
        self.require(
            written.sha256 == meta.sha256, "put and get disagree on the hash"
        )
        self.require(
            meta.key == f"{self.base}/a.txt", "key is not reported as given"
        )
        self.require(bool(meta.modified), "modification time is missing")


class Survive(Probe):
    """Every byte value and the empty object survive."""

    name = "survive"

    def run(self) -> None:
        """Writes every byte value and an empty object.

        Raises:
            ConformanceError: If the binary or empty content changes, or
                the empty object's size is not 0.
        """
        self.store.put(f"{self.base}/bin", BINARY)
        self.store.put(f"{self.base}/empty", b"")
        self.require(
            self.store.get(f"{self.base}/bin")[0] == BINARY,
            "binary data changed",
        )
        self.require(
            self.store.get(f"{self.base}/empty")[0] == b"",
            "empty object changed",
        )
        self.require(
            self.store.head(f"{self.base}/empty").size == 0,
            "empty size is wrong",
        )


class Scale(Probe):
    """A one-mebibyte object round-trips."""

    name = "scale"

    def run(self) -> None:
        """Writes and reads back one mebibyte.

        Raises:
            ConformanceError: If the content read back differs from what
                was written.
        """
        data = (BINARY * (LARGE_BYTES // len(BINARY)))[:LARGE_BYTES]
        self.store.put(f"{self.base}/large", data)
        self.require(
            self.store.get(f"{self.base}/large")[0] == data,
            "large object changed",
        )


class Overwrite(Probe):
    """An unconditional put replaces the object."""

    name = "overwrite"

    def run(self) -> None:
        """Writes one key twice.

        Raises:
            ConformanceError: If the replacement is not what a read returns.
        """
        self.store.put(f"{self.base}/o", b"one")
        second = b"two!"
        self.store.put(f"{self.base}/o", second)
        content, meta = self.store.get(f"{self.base}/o")
        self.require(
            content == second and meta.size == len(second),
            "overwrite not visible",
        )


class Miss(Probe):
    """Reading a missing object is `AbsentError`; `exists` says no."""

    name = "miss"

    def run(self) -> None:
        """Reads a missing key and checks `exists` both ways.

        Raises:
            ConformanceError: If `get` or `head` of a missing key does not
                raise `AbsentError`, or `exists` is wrong for a missing or
                written key.
        """
        self.raises(
            objectstore.AbsentError,
            lambda: self.store.get(f"{self.base}/nope"),
            "get of a missing key",
        )
        self.raises(
            objectstore.AbsentError,
            lambda: self.store.head(f"{self.base}/nope"),
            "head of a missing key",
        )
        self.require(
            not self.store.exists(f"{self.base}/nope"), "a missing key exists"
        )
        self.store.put(f"{self.base}/there", b"x")
        self.require(
            self.store.exists(f"{self.base}/there"),
            "a written key does not exist",
        )


class Headcheck(Probe):
    """`head` reports what `get` reports."""

    name = "headcheck"

    def run(self) -> None:
        """Compares `head` and `get` of one object.

        Raises:
            ConformanceError: If the two disagree on the hash.
        """
        self.store.put(f"{self.base}/h", b"head me")
        self.require(
            self.store.head(f"{self.base}/h").sha256
            == self.store.get(f"{self.base}/h")[1].sha256,
            "head and get disagree",
        )


class Create(Probe):
    """A conditional put creates once and then refuses without changes."""

    name = "create"

    def run(self) -> None:
        """Creates one key twice with `exclusive`.

        Raises:
            ConformanceError: If the second conditional put does not raise
                `ExistsError`, or it changes the object.
        """
        key = f"{self.base}/once"
        self.store.put(key, b"first", exclusive=True)
        self.raises(
            objectstore.ExistsError,
            lambda: self.store.put(key, b"second", exclusive=True),
            "second conditional put",
        )
        self.require(
            self.store.get(key)[0] == b"first",
            "a refused put changed the object",
        )


class Stampede(Probe):
    """Of several simultaneous conditional puts exactly one wins."""

    name = "stampede"

    def run(self) -> None:
        """Races conditional creates of one key.

        Raises:
            ConformanceError: If a racer fails with any error other than
                `ExistsError`, a racer does not finish, or the outcomes are
                not one winner and the rest refused.
        """
        key = f"{self.base}/race"
        self.race(
            lambda index: self.store.put(
                key, f"racer-{index}".encode(), exclusive=True
            ),
            objectstore.ExistsError,
        )


class Swap(Probe):
    """A versioned put or delete acts only on the version it names."""

    name = "swap"

    def run(self) -> None:
        """Swaps and deletes from current, stale and missing versions.

        Raises:
            ConformanceError: If a put or delete with a stale version, or on
                a missing object, does not raise `ConflictError` or changes
                the object, or one with the current version does not act.
        """
        key = f"{self.base}/swap"
        first = self.store.put(key, b"first")
        self.require(
            first.version is not None, "the backend reports no version"
        )
        second = self.store.put(key, b"second", expected=first.version)
        self.require(
            self.store.get(key)[0] == b"second",
            "a matching swap did not write",
        )
        self.raises(
            objectstore.ConflictError,
            lambda: self.store.put(key, b"third", expected=first.version),
            "swap from a stale version",
        )
        self.require(
            self.store.get(key)[0] == b"second",
            "a refused swap changed the object",
        )
        self.raises(
            objectstore.ConflictError,
            lambda: self.store.delete(key, expected=first.version),
            "delete of a stale version",
        )
        self.require(
            self.store.exists(key), "a refused delete removed the object"
        )
        self.store.delete(key, expected=second.version)
        self.require(
            not self.store.exists(key), "a matching delete kept the object"
        )
        self.raises(
            objectstore.ConflictError,
            lambda: self.store.put(key, b"x", expected=second.version),
            "swap of a missing object",
        )


class Contend(Probe):
    """Of several swaps from the same version exactly one wins."""

    name = "contend"

    def run(self) -> None:
        """Races swaps of one key from the same version.

        Raises:
            ConformanceError: If a racer fails with any error other than
                `ConflictError`, or the outcomes are not one winner and the
                rest refused.
        """
        key = f"{self.base}/race"
        version = self.store.put(key, b"start").version
        self.race(
            lambda index: self.store.put(
                key, f"racer-{index}".encode(), expected=version
            ),
            objectstore.ConflictError,
        )


class Scan(Probe):
    """Listing is by prefix, sorted by key, and sees nested keys."""

    name = "scan"

    def run(self) -> None:
        """Lists nested keys under several prefixes.

        Raises:
            ConformanceError: If a listing is not exactly the keys under
                the prefix in sorted order, or an unused prefix is not empty.
        """
        base = self.base
        for name in ("b/2", "a/1", "a/3", "ab/1", "c"):
            self.store.put(f"{base}/{name}", name.encode())
        keys = [m.key for m in self.store.catalog(f"{base}/")]
        expected = [f"{base}/{n}" for n in ("a/1", "a/3", "ab/1", "b/2", "c")]
        self.require(keys == expected, f"listing {keys}")
        nested = [m.key for m in self.store.catalog(f"{base}/a/")]
        self.require(
            nested == [f"{base}/a/1", f"{base}/a/3"], f"prefix a/ gave {nested}"
        )
        self.require(
            self.store.catalog(f"{base}/zzz") == [], "empty prefix not empty"
        )


class Paginate(Probe):
    """More objects than one page are all listed once."""

    name = "paginate"

    def run(self) -> None:
        """Lists more objects than one page holds.

        Raises:
            ConformanceError: If the listing loses or repeats a key.
        """
        names = [f"{self.base}/page/{n:03d}" for n in range(PAGE_OBJECTS)]
        for name in names:
            self.store.put(name, name.encode())
        self.require(
            [m.key for m in self.store.catalog(f"{self.base}/page/")] == names,
            "paginated listing lost or repeated keys",
        )


class Erase(Probe):
    """Delete removes the object and is idempotent."""

    name = "check"

    def run(self) -> None:
        """Deletes one key twice and a key that never existed.

        Deleting the same key again, or a key that never existed, must not
        raise; any error the backend raises there propagates.

        Raises:
            ConformanceError: If the object still exists after it is
                deleted.
        """
        self.store.put(f"{self.base}/d", b"x")
        self.store.delete(f"{self.base}/d")
        self.require(
            not self.store.exists(f"{self.base}/d"),
            "deleted object still exists",
        )
        self.store.delete(f"{self.base}/d")
        self.store.delete(f"{self.base}/never-existed")


class Refuse(Probe):
    """Unsafe keys are refused before reaching the backend."""

    name = "refuse"

    def run(self) -> None:
        """Writes and reads unsafe keys.

        Raises:
            ConformanceError: If `put` or `get` of an unsafe key does not
                raise `StoreError`.
        """
        for bad in ("", "/lead", "trail/", "a//b", "a/../b", "..", "a/./b"):
            self.raises(
                objectstore.StoreError,
                functools.partial(self.store.put, bad, b"x"),
                f"put of key {bad!r}",
            )
            self.raises(
                objectstore.StoreError,
                functools.partial(self.store.get, bad),
                f"get of key {bad!r}",
            )


class Isolate(Probe):
    """Objects written under one prefix are not listed under a sibling."""

    name = "isolate"

    def run(self) -> None:
        """Lists one of two sibling prefixes.

        Raises:
            ConformanceError: If a sibling prefix's objects appear in the
                listing.
        """
        self.store.put(f"{self.base}/left/x", b"l")
        self.store.put(f"{self.base}/right/x", b"r")
        self.require(
            [m.key for m in self.store.catalog(f"{self.base}/left/")]
            == [f"{self.base}/left/x"],
            "a sibling prefix leaked into the listing",
        )
