"""The data-side checks a drafted charter's slots must pass on `X`."""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

import pandas

from scmle.assurance.framing import refusal
from scmle.assurance.framing.draft import records

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample:
    """The exploration rows a draft is checked against.

    Attributes:
        frame: The exploration rows.
        source: The source description, for the target-time column.
    """

    frame: pandas.DataFrame
    source: records.Offer

    def vet(self, slots: Mapping[str, Any]) -> tuple[records.Probe, ...]:
        """Runs the data-side checks on the slots, using `X` rows only.

        Args:
            slots: The drafted slots; only the ones present are checked.

        Returns:
            The checks in the order target, prediction moment, unit and
            population, for the slots present.
        """
        found: list[records.Probe] = []
        target = slots.get("target")
        if target is not None:
            found.append(self.audit(target))
        moment = slots.get("prediction_moment")
        if moment is not None:
            timing = self.order(moment)
            if timing is not None:
                found.append(timing)
        declared = slots.get("unit")
        if declared:
            found.append(self.unit(declared))
        population = slots.get("population")
        if population:
            found.append(self.coverage(population))
        return tuple(found)

    def unit(self, declared: Any) -> records.Probe:
        """Checks that the unit's key columns exist and identify rows.

        Args:
            declared: The drafted unit slot: a column name or a list of
                them.

        Returns:
            A blocking `unit_exists` failure when a key column is missing,
            otherwise `unit_unique`, which fails (without blocking) when the
            share of duplicate keys exceeds the tolerance.
        """
        keys = [declared] if isinstance(declared, str) else list(declared)
        if not all(k in self.frame.columns for k in keys):
            return records.Probe(
                name="unit_exists",
                ok=False,
                blocking=True,
                detail=f"{keys} missing",
            )
        share = float(self.frame.duplicated(subset=keys).mean())
        return records.Probe(
            name="unit_unique",
            ok=share <= records.UNIT_DUPLICATE_TOLERANCE,
            blocking=False,
            detail=f"duplicate share {share:.4f}",
        )

    def coverage(self, population: Any) -> records.Probe:
        """Checks that the population predicate selects some but not all rows.

        Args:
            population: The drafted population predicate.

        Returns:
            `population_coverage`, which blocks when the predicate is not
            understood and fails when it selects too few or every row.
        """
        ids = refusal.Population(self.frame).members(population)
        share = None if ids is None else len(ids) / max(len(self.frame), 1)
        ok = share is not None and records.MIN_POPULATION_SHARE <= share < 1.0
        return records.Probe(
            name="population_coverage",
            ok=ok,
            blocking=ids is None,
            detail="predicate not understood"
            if share is None
            else f"selects {share:.3f} of the rows",
        )

    def audit(self, target: Any) -> records.Probe:
        """Checks that the target column exists and is usable.

        Args:
            target: The drafted target slot.

        Returns:
            A blocking `target_exists` failure when the column is missing,
            otherwise `target_complete`, which fails (without blocking) when
            too many values are missing or the column is constant.
        """
        if target not in self.frame.columns:
            return records.Probe(
                name="target_exists",
                ok=False,
                blocking=True,
                detail=f"{target} missing",
            )
        missing = float(self.frame[target].isna().mean())
        constant = (
            self.frame[target].nunique(dropna=True)
            < records.MIN_DISTINCT_VALUES
        )
        return records.Probe(
            name="target_complete",
            ok=missing <= records.MAX_TARGET_MISSING and not constant,
            blocking=False,
            detail=f"missing share {missing:.3f}; constant={constant}",
        )

    def order(self, moment: Any) -> records.Probe | None:
        """Checks that the prediction moment comes before the target time.

        Args:
            moment: The drafted prediction-moment slot.

        Returns:
            A blocking `moment_exists` failure when the column is missing,
            the blocking `moment_before_target` check when the target-time
            column is in the rows, otherwise None.
        """
        if moment not in self.frame.columns:
            return records.Probe(
                name="moment_exists",
                ok=False,
                blocking=True,
                detail=f"{moment} missing",
            )
        if self.source.time not in self.frame.columns:
            return None
        start = pandas.to_datetime(self.frame[moment], errors="coerce")
        end = pandas.to_datetime(self.frame[self.source.time], errors="coerce")
        bad = int((start >= end).sum())
        return records.Probe(
            name="moment_before_target",
            ok=bad <= records.MAX_MOMENT_VIOLATIONS,
            blocking=True,
            detail=f"{bad} rows have the moment at or after the target time",
        )
