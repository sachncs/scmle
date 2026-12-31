"""The registered probes C20 draws its population from.

Part A of docs/preregistration/c20.md covers every probe class registered
in `probe.Probe.registry` once every R1 probe package is imported. The
registry fills as modules are imported, so `Catalogue.load` imports them
all first and then takes a snapshot, with a digest the run records: R2 may
add probes, and a result is read against the registry it saw.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import importlib
import logging
import pkgutil
from typing import ClassVar

from scmle.evaluation.holistic import probe

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Catalogue:
    """A snapshot of the probe registry.

    Attributes:
        registry: Catalogue id to its registered probe classes.
        packages: Probe packages walked whole.
        modules: Probe modules imported one by one.
    """

    packages: ClassVar[tuple[str, ...]] = tuple(
        f"scmle.evaluation.{name}"
        for name in (
            "holistic",
            "fairness",
            "adversarial",
            "privacy",
            "behaviour",
            "stress",
            "performance",
        )
    )
    modules: ClassVar[tuple[str, ...]] = (
        "scmle.evaluation.slicing",
        "scmle.evaluation.calibration.sweep",
        "scmle.evaluation.calibration.groups",
        "scmle.evaluation.calibration.survival",
        "scmle.evaluation.calibration.selective",
        *(
            f"scmle.explainability.{name}"
            for name in (
                "shapley",
                "sanity",
                "faithfulness",
                "shadows",
                "stability",
                "ale",
                "surrogate",
                "anchors",
                "disagreement",
            )
        ),
    )

    registry: Mapping[str, tuple[type[probe.Probe], ...]]

    @classmethod
    def load(cls) -> "Catalogue":
        """Imports every probe module and snapshots the registry.

        Returns:
            The catalogue.
        """
        names = list(cls.modules)
        for package in cls.packages:
            found = importlib.import_module(package)
            names.extend(
                info.name
                for info in pkgutil.walk_packages(found.__path__, f"{package}.")
            )
        for name in names:
            importlib.import_module(name)
        registry = {
            code: tuple(members)
            for code, members in sorted(probe.Probe.registry.items())
        }
        logger.info(
            "catalogue: %d ids, %d probe classes",
            len(registry),
            len(cls.classes(registry)),
        )
        return cls(registry=registry)

    @staticmethod
    def classes(
        registry: Mapping[str, tuple[type[probe.Probe], ...]],
    ) -> dict[str, type[probe.Probe]]:
        """The registered probe classes by name, each once.

        Args:
            registry: Catalogue id to its probe classes.

        Returns:
            Probe name to class, in registry order.
        """
        found: dict[str, type[probe.Probe]] = {}
        for members in registry.values():
            for member in members:
                found.setdefault(member.name, member)
        return found

    @property
    def probes(self) -> dict[str, type[probe.Probe]]:
        """The registered probe classes by name, each once.

        Returns:
            Probe name to class.
        """
        return self.classes(self.registry)

    @property
    def pairs(self) -> int:
        """The number of (id, class) pairs.

        Returns:
            The count.
        """
        return sum(len(members) for members in self.registry.values())

    def digest(self) -> str:
        """SHA-256 over every id and the qualified name of its classes.

        Returns:
            The hex digest.
        """
        text = "\n".join(
            f"{code}:{member.__module__}.{member.__qualname__}"
            for code, members in self.registry.items()
            for member in members
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def encode(self) -> dict[str, object]:
        """The snapshot's size and digest, for the stored result.

        Returns:
            Ids, classes, pairs and the digest.
        """
        return {
            "ids": len(self.registry),
            "classes": len(self.probes),
            "pairs": self.pairs,
            "digest": self.digest(),
        }
