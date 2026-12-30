"""Reproducibility across places: tolerances declared before the run.

`Tolerances` fixes, before any run, how far each metric of a result may differ
between the local reference and another place. `Tolerances.compare` reports
every metric: within tolerance or not, the difference and the tolerance. A
miss is published in the report; nothing is retuned afterwards.
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any

from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tolerances:
    """Allowed absolute differences, declared in advance.

    Attributes:
        absolute: Metric name to allowed absolute difference.
        default: Allowed difference for a metric not listed.
    """

    absolute: Mapping[str, float]
    default: float = 0.0

    def __post_init__(self) -> None:
        """Validates the declaration.

        Raises:
            ConfigError: If a tolerance is negative or not finite.
        """
        values = [*self.absolute.values(), self.default]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise errors.ConfigError("tolerances must be finite and >= 0")

    def lookup(self, name: str) -> float:
        """Looks up the tolerance of one metric.

        Args:
            name: Metric name.

        Returns:
            The allowed absolute difference: the listed one, or `default`.
        """
        return self.absolute.get(name, self.default)

    def compare(
        self,
        reference: Mapping[str, float],
        candidate: Mapping[str, float],
        *,
        place: str,
    ) -> dict[str, Any]:
        """Compares a result with the local reference under these tolerances.

        Args:
            reference: Metrics from the local reference run.
            candidate: Metrics from the run elsewhere.
            place: Name of the place (for example `local`, `cluster`).

        Returns:
            A report with one row per metric and an overall
            `within_tolerance`. A metric missing on either side is a miss.
        """
        rows = []
        for name in sorted(set(reference) | set(candidate)):
            tolerance = self.lookup(name)
            if name not in reference or name not in candidate:
                rows.append(
                    {"metric": name, "within": False, "reason": "missing"}
                )
                continue
            difference = abs(float(reference[name]) - float(candidate[name]))
            rows.append(
                {
                    "metric": name,
                    "reference": reference[name],
                    "candidate": candidate[name],
                    "difference": difference,
                    "tolerance": tolerance,
                    "within": difference <= tolerance,
                }
            )
        within = all(row["within"] for row in rows)
        logger.info("reproducibility at %s: within=%s", place, within)
        return {"place": place, "within_tolerance": within, "metrics": rows}
