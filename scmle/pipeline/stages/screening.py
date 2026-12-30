"""Leakage screening and feature synthesis of the profile stage."""

import dataclasses
import logging
from typing import Any

import pandas

from scmle.assurance.charter import ingest
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.pipeline import engine
from scmle.pipeline import grouping
from scmle.pipeline import products
from scmle.pipeline import synthesis
from scmle.pipeline.stages import surveying

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Screen(products.Derived):
    """The rows with the features synthesised through the as-of views.

    Attributes:
        frame: The rows, with the synthesised columns when a plan ran.
        ingest: The declared-source ingestion, or None when the project
            declared none.
    """

    frame: pandas.DataFrame
    ingest: synthesis.Output | None

    def summary(self) -> object:
        """The columns and the ingestion's summary.

        Returns:
            The identity of the screened rows.
        """
        return {
            "columns": [str(column) for column in self.frame.columns],
            "ingest": None if self.ingest is None else self.ingest.summary,
        }


class Screening(surveying.Surveying):
    """The leakage policy enforced and the feature set synthesised.

    Part of `Profiling`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def enforce(self, spec: tasks.Config, profile: Any) -> None:
        """Applies the leakage policy to the profile's leakage evidence.

        Args:
            spec: The project specification.
            profile: The dataset profile.

        Raises:
            BlockedError: If `leakage_policy` is `block` and a leakage
                hypothesis was raised or a screened column could not be
                checked.
        """
        if profile.untested:
            if spec.leakage == "block":
                raise errors.BlockedError(
                    f"WARNING {profile.admonition}; leakage_policy="
                    "'block' does not train on unchecked suspicion (use "
                    "'warn' to proceed with the columns unchecked)",
                    {"leakage": dict(profile.leakage)},
                )
            logger.warning(
                "WARNING %s; the test score is provisional",
                profile.admonition,
            )
        probe = profile.leakage.get("probe", {})
        missed = sorted(d for d, hit in probe.items() if not hit)
        if missed:
            logger.warning(
                "WARNING on these rows the leakage screen did not find the "
                "planted %s: a leak of that kind may remain undetected",
                ", ".join(missed),
            )
        if spec.leakage == "block":
            leaks = profile.blockers
            if leaks:
                raise errors.BlockedError(
                    "unresolved leakage risk (permutation screen, "
                    f"Benjamini-Yekutieli level {profile.leakage['alpha']}): "
                    + ", ".join(leaks),
                    {"leakage": dict(profile.leakage)},
                )
        elif profile.leakage.get("suspects"):
            logger.warning(
                "leakage suspect(s) %s stay in the features; the test score "
                "is provisional until a person settles them (declare the "
                "column unavailable at prediction, or attest it)",
                ", ".join(sorted(set(map(str, profile.leakage["suspects"])))),
            )

    def synthesize(
        self, board: engine.Board, frame: pandas.DataFrame
    ) -> Screen:
        """Adds the synthesized features before the data are split.

        Does nothing unless the data spec names an `ingest_plan`, which needs
        a charter with an `ingest` block. The plan reads the database through
        the as-of views, so no feature uses a fact recorded after its row's
        cutoff; the confirmation set does not exist yet. A unit verdict of
        `coarser` or `unknown`, or views that do not reproduce the reconciled
        totals, block the run (the ingest stage raises `BlockedError`).

        Args:
            board: The run's board, holding the specification and run store.
            frame: The loaded data.

        Returns:
            The screen: the frame with the synthesized columns appended, or
            `frame` itself and no ingestion when no ingest plan and no
            charter ingest block are set.

        Raises:
            ConfigError: If only one of the ingest plan and the charter block
                is set, or a synthesized name collides with a column.
        """
        data = board.services.spec.data
        path = board.services.spec.charter
        block = (
            sealing.File(path=str(path)).read().charter.ingest if path else None
        )
        if not data.ingest:
            if block is not None:
                raise errors.ConfigError(
                    "the charter has an ingest block but data.ingest_plan is "
                    "not set"
                )
            return Screen(frame=frame, ingest=None)
        if block is None:
            raise errors.ConfigError(
                "data.ingest_plan needs a charter with an ingest block"
            )
        result = synthesis.Recipe.read(data.ingest, block).run(
            frame,
            board.services.store.directory
            if board.services.store is not None
            else None,
        )
        clash = sorted(set(result.features.columns) & set(frame.columns))
        if clash:
            raise errors.ConfigError(
                f"synthesized features collide with columns: {clash}"
            )
        merged = pandas.concat(
            [frame.reset_index(drop=True), result.features], axis=1
        )
        if block.entity is not None:
            merged = self.regroup(board, block.entity, merged)
        for name, document in result.documents.items():
            board.journal.write(name, document)
        board.journal.emit(
            "ingest.completed",
            f"{result.declared} features synthesized through the as-of views",
            (synthesis.MANIFEST, synthesis.PROVENANCE),
            result.summary,
        )
        return Screen(frame=merged, ingest=result)

    def regroup(
        self,
        board: engine.Board,
        entity: ingest.Entity,
        frame: pandas.DataFrame,
    ) -> pandas.DataFrame:
        """Makes the resolved entity the split's group column.

        Args:
            board: The run's board; its specification gains the group column.
            entity: The charter's entity block.
            frame: The data with the synthesized features.

        Returns:
            The frame with the resolved entity column added.

        Raises:
            ConfigError: If the data spec names a group column, or the
                resolved column collides with a column of the table.
        """
        data = board.services.spec.data
        if data.group:
            raise errors.ConfigError(
                f"data.group {data.group!r} conflicts with the "
                "charter's entity block, which supplies the group column "
                f"{entity.column!r}"
            )
        if entity.column in frame.columns:
            raise errors.ConfigError(
                f"the entity group column {entity.column!r} collides with a "
                "column of the table"
            )
        groups, document = grouping.Grouping(entity=entity).resolve(frame)
        frame = frame.assign(**{entity.column: groups})
        board.amend(
            board.services.spec.model_copy(
                update={
                    "data": data.model_copy(update={"group": entity.column})
                }
            )
        )
        board.journal.write("entity_resolution.json", document)
        board.journal.emit(
            "ingest.entities",
            f"{document['records']} rows resolved to {document['groups']} "
            f"entities; the split groups by {entity.column!r}",
            ("entity_resolution.json",),
            {"tier": document["tier"], "groups": document["groups"]},
        )
        return frame
