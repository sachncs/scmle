"""Bounded host observations used by the pre-training capability gate."""

import datetime
import importlib.metadata
import logging
import os
import pathlib
import re
import shutil
import sys
from typing import Any
from typing import TYPE_CHECKING

from scmle.contracts import capabilities
from scmle.contracts import errors

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)
OBSERVATION_SCHEMA_VERSION = 1
BYTES_PER_GB = 1024**3
WINDOWS = sys.platform == "win32"
PROJECT_DISTRIBUTION = "scmle"
CORE_EXTRA = "core"
EXTRA_MARKER = re.compile(r";\s*extra\s*==\s*['\"]([^'\"]+)['\"]")
REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


class Extras:
    """Which project extras are installed, read from distribution metadata.

    No extra is imported: an extra counts as installed when every
    distribution it requires has readable metadata.
    """

    @classmethod
    def optionals(
        cls,
    ) -> tuple[frozenset[str], dict[str, bool | None], dict[str, str]]:
        """Observes project extras by checking their declared distributions.

        An extra counts as installed only when every distribution it
        requires has readable metadata.

        Returns:
            A triple: the extras observed as installed, each extra's
            observation (True or False; the core extra is always True), and
            the source of each observation.
        """
        observations: dict[str, bool | None] = {CORE_EXTRA: True}
        sources = {"extra:core": "running scmle package"}
        for extra, packages in cls.inventory().items():
            observations[extra] = all(
                cls.present(package) for package in packages
            )
            sources[f"extra:{extra}"] = "importlib.metadata"
        available = frozenset(
            extra
            for extra, observed in observations.items()
            if observed is True
        )
        return available, observations, sources

    @staticmethod
    def inventory() -> dict[str, tuple[str, ...]]:
        """Reads the installed distribution metadata without importing extras.

        Returns:
            A mapping from extra name to the sorted, de-duplicated names of
            the distributions it requires. Empty if the project metadata
            cannot be read.
        """
        try:
            requirements: Iterable[str] = (
                importlib.metadata.requires(PROJECT_DISTRIBUTION) or ()
            )
        except importlib.metadata.PackageNotFoundError:
            # handled: project not installed gives empty mapping, documented
            logger.warning(
                "%s is not installed; no extras observed", PROJECT_DISTRIBUTION
            )
            return {}
        except (ValueError, OSError) as error:
            # handled: unreadable project metadata gives empty mapping,
            # documented
            logger.warning(
                "project metadata unreadable; no extras observed: %s", error
            )
            return {}
        grouped: dict[str, list[str]] = {}
        for requirement in requirements:
            marker = EXTRA_MARKER.search(requirement)
            name = REQUIREMENT_NAME.match(requirement)
            if marker is None or name is None:
                continue
            grouped.setdefault(marker.group(1), []).append(name.group(1))
        return {
            extra: tuple(sorted(set(packages)))
            for extra, packages in grouped.items()
        }

    @staticmethod
    def present(package: str) -> bool:
        """Returns whether distribution metadata for `package` is available.

        Args:
            package: Distribution name to look up.

        Returns:
            True if the installed version of the distribution can be read.
        """
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            # handled: missing distribution reported as not installed (False)
            return False
        except (ValueError, OSError) as error:
            # handled: unreadable metadata returns False; docstring ties True
            # to readability
            logger.warning("metadata of %s unreadable: %s", package, error)
            return False
        return True


class Observation(Extras):
    """A bounded, serializable snapshot of facts used at a capability gate."""

    __slots__ = (
        "captured",
        "disk",
        "environment",
        "observations",
        "sources",
    )

    def __init__(
        self,
        environment: capabilities.Environment,
        *,
        captured: str,
        disk: str,
        observations: dict[str, bool | None],
        sources: dict[str, str],
    ) -> None:
        """Initializes an observation holding only plain values.

        Args:
            environment: The observed capability environment.
            captured: ISO 8601 timestamp of the observation.
            disk: Path whose filesystem free space was measured.
            observations: For each project extra, whether it was found
                installed (None if unknown).
            sources: For each observed fact, how it was obtained.

        Raises:
            TypeError: If `environment` is not a `Environment`.
        """
        if not isinstance(environment, capabilities.Environment):
            raise errors.KindError("environment must be Environment")
        self.environment = environment
        self.captured = captured
        self.disk = disk
        self.observations = dict(sorted(observations.items()))
        self.sources = dict(sorted(sources.items()))

    def encode(self) -> dict[str, Any]:
        """Returns reviewable evidence, including unknown values as null.

        Returns:
            The schema version, capture time, disk path, environment, each
            observed fact with its source, and each optional extra.
        """
        environment = self.environment
        values = {
            "cpu_cores": environment.cores,
            "memory_gb": environment.memory,
            "disk_gb": environment.disk,
            "gpu_available": environment.available,
            "network_available": environment.online,
        }
        return {
            "schema_version": OBSERVATION_SCHEMA_VERSION,
            "captured_at": self.captured,
            "disk_path": self.disk,
            "environment": {
                **values,
                "available_extras": sorted(environment.extras),
            },
            "observations": {
                name: {
                    "value": value,
                    "source": self.sources.get(name, "unknown"),
                }
                for name, value in values.items()
            },
            "optional_extras": {
                name: {
                    "available": available,
                    "source": self.sources.get(f"extra:{name}", "unknown"),
                }
                for name, available in self.observations.items()
            },
        }

    @classmethod
    def observe(cls, disk: str | pathlib.Path | None = None) -> "Observation":
        """Captures only the bounded host facts capability declarations need.

        A failed probe yields None. The capability registry then rejects a
        declaration that requires that fact instead of treating the probe
        failure as proof that the resource exists.

        Args:
            disk: Path whose filesystem free space is measured; defaults to
                the current working directory.

        Returns:
            The observation: CPU cores, memory, free disk space and
            installed extras, with the source of each. GPU and network
            availability are never probed and are recorded as unknown.
        """
        cores, coresource = cls.processors()
        memory, memorysource = cls.memory()
        selected = pathlib.Path(disk or pathlib.Path.cwd())
        free, freesource = cls.freespace(selected)
        extras, found, sources = cls.optionals()
        environment = capabilities.Environment(
            extras=extras,
            cores=cores,
            memory=memory,
            disk=free,
            # These are intentionally not guessed here. A capability
            # that declares either requirement therefore fails closed.
            available=None,
            online=None,
        )
        logger.info(
            "host observed: %s cores, %s GB memory, %s GB free",
            cores,
            memory,
            free,
        )
        return cls(
            environment,
            captured=datetime.datetime.now(datetime.UTC).isoformat(),
            disk=str(selected),
            observations=found,
            sources={
                "cpu_cores": coresource,
                "memory_gb": memorysource,
                "disk_gb": freesource,
                **sources,
            },
        )

    @staticmethod
    def processors() -> tuple[int | None, str]:
        """Returns CPUs available to this process, respecting affinity.

        Returns:
            The CPU count and its source, or None and "unknown".
        """
        probe = getattr(os, "sched_getaffinity", None)
        try:
            affinity = probe(0) if probe is not None else None
        except OSError as error:
            # handled: affinity probe failure falls back; source label names
            # os.cpu_count
            logger.warning(
                "CPU affinity unreadable, using cpu_count: %s", error
            )
            affinity = None
        if affinity:
            return len(affinity), "os.sched_getaffinity"
        try:
            count = os.cpu_count()
        except NotImplementedError:
            # handled: cpu_count unsupported yields (None, 'unknown') source
            logger.warning("CPU count unsupported on this platform")
            count = None
        return (count, "os.cpu_count") if count else (None, "unknown")

    @classmethod
    def memory(cls) -> tuple[float | None, str]:
        """Returns physical memory capacity from portable probes.

        POSIX hosts report it through `sysconf`. Windows has no `sysconf`,
        so it is read from `psutil` (a Windows-only core dependency).

        Returns:
            The capacity in gigabytes and its source, or None and "unknown".
        """
        try:
            pages: object = os.sysconf("SC_PHYS_PAGES")
            size: object = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            # handled: no sysconf: Windows psutil probe or (None, 'unknown')
            return cls.windows() if WINDOWS else (None, "unknown")
        if not isinstance(pages, int) or not isinstance(size, int):
            return None, "unknown"
        if pages <= 0 or size <= 0:
            return None, "unknown"
        return pages * size / BYTES_PER_GB, "os.sysconf(SC_PHYS_PAGES)"

    @staticmethod
    def windows() -> tuple[float | None, str]:
        """Returns total physical memory on Windows from `psutil`.

        Returns:
            The capacity in gigabytes and its source, or None and "unknown".
        """
        try:
            import psutil  # noqa: PLC0415 -- Windows-only dependency  # pyright: ignore[reportMissingModuleSource]  # psutil is a Windows-only dependency and ships no stub source here

            total = psutil.virtual_memory().total
        except (ImportError, OSError, AttributeError) as error:
            # handled: psutil unavailable or failing reported as unknown
            logger.warning(
                "memory capacity unreadable through psutil: %s", error
            )
            return None, "unknown"
        if not isinstance(total, int) or total <= 0:
            return None, "unknown"
        return total / BYTES_PER_GB, "psutil.virtual_memory()"

    @staticmethod
    def freespace(path: pathlib.Path) -> tuple[float | None, str]:
        """Returns the free space of the filesystem containing `path`.

        Args:
            path: Any path on the filesystem to measure.

        Returns:
            The free space in gigabytes and a description of the source, or
            None and "unknown" if the filesystem cannot be queried.
        """
        try:
            free = shutil.disk_usage(path).free
        except OSError as error:
            # handled: disk query failure returned as None/'unknown',
            # documented
            logger.warning("free space of %s unreadable: %s", path, error)
            return None, "unknown"
        return free / BYTES_PER_GB, f"shutil.disk_usage({path})"
