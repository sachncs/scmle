"""The cells of the corruption grid that `corruption.Severity` scores."""

import dataclasses
import logging

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grid:
    """The cells of the corruption grid as they are scored.

    Attributes:
        table: Per type and severity, the relative drop or the outcome
            label (`inapplicable`, `refused`, `silent`).
        scored: The relative drop of every scored cell.
        silent: The silently mis-predicted cells, as `type@severity`.
    """

    table: dict[str, dict[str, float | str]]
    scored: dict[tuple[str, int], float]
    silent: list[str]

    def record(
        self, kind: str, severity: int, drop: float | None, label: str
    ) -> None:
        """Adds one cell.

        Args:
            kind: The corruption type.
            severity: The severity.
            drop: The relative drop, None when not scored.
            label: The outcome label.
        """
        cells = self.table.setdefault(kind, {})
        cells[str(severity)] = label if drop is None else drop
        if drop is not None:
            self.scored[kind, severity] = drop
        if label == "silent":
            self.silent.append(f"{kind}@{severity}")
