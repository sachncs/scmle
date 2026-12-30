"""Quantile brackets and interval coverage of the package."""

import dataclasses
import logging
from typing import Any

import numpy

import scmle.artifacts.bundle
from scmle.assurance import coverage_confirm
from scmle.assurance import coverage_run
from scmle.assurance import coverage_slices
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import conformal
from scmle.evaluation import quantile
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import diagnosis
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import scoring
from scmle.pipeline.stages import selecting
from scmle.preparation import preprocessing

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Uncertainty:
    """The bundle's uncertainty evidence and its coverage on the test rows.

    Attributes:
        conformal: The conformal calibration, or None.
        quantile: The calibrated quantile models, or None.
        curve: The quantile band's coverage at each nominal level, or None
            when not measured.
        report: The measured coverage report, or None when not measured.
    """

    conformal: conformal.Calibrator | None
    quantile: quantile.Intervals | None
    curve: list[dict[str, float]] | None = None
    report: records.Layout | None = None

    def equip(self, bundle: scmle.artifacts.bundle.Bundle) -> None:
        """Stores a measured coverage report on the bundle.

        Args:
            bundle: The model bundle, not yet saved.
        """
        if self.report is not None:
            bundle.report = self.report

    def entries(self) -> records.Layout:
        """The evaluation record's coverage entry, when one was measured.

        Returns:
            `quantile_coverage`, or nothing.
        """
        if self.curve is None:
            return {}
        return {"quantile_coverage": self.curve}


class Bracketing(diagnosis.Diagnosis):
    """Quantile brackets, interval coverage and the opening of `C`.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def settle(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
    ) -> None:
        """Opens `C` once the bundle and its calibration are frozen.

        Only for a charter that asked for the coverage claim on `C`: the
        ledger was held back, and now registers the coverage claim with the
        others and tests everything in the one opening. If the coverage claim
        cannot be built (no registered claim hash or no conformal calibration
        on the bundle), its document is written as not evaluated. Does nothing
        when no ledger is pending.

        Args:
            board: The run's board, holding the selection's pending ledger.
            bundle: The frozen model bundle, whose conformal calibration the
                coverage claim tests.
        """
        pending = board.get(selecting.Choice).ledger
        if pending is None:
            return
        logger.info("opening the confirmation set once the bundle is frozen")
        task = board.get(profiling.Partition).task
        claim = board.get(examination.Decision).claim
        runner = None
        if claim is not None:
            runner = coverage_confirm.Confirmation.rig(
                bundle, task.value, claim
            )
        if runner is None:
            board.journal.write(
                coverage_confirm.DOCUMENT,
                coverage_confirm.Confirmation.abstain(
                    "the bundle holds no conformal calibration, so there is "
                    "no interval or set to test on C"
                ),
            )
        profiling.Profiling().conclude(board, pending, pending.subject, runner)

    def bracket(self, board: engine.Board) -> quantile.Intervals | None:
        """Fits and calibrates the low and high quantile models (regression).

        Both models are boosted trees on the standard preprocessing. Each
        cross-validation fold fits them on its training rows and records by
        how much each held-out row misses the band (negative inside it); the
        final pair is fit on all development rows.

        Args:
            board: The run's board, holding the split, plan and budget.

        Returns:
            The intervals, or None for classification, when the time budget
            is spent or too few held-out rows exist.
        """
        partition = board.get(profiling.Partition)
        task = partition.task
        if task is not tasks.Task.REGRESSION:
            return None
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        if cost.Schedule(board=board).halt(selected, "quantile intervals"):
            return None
        split = partition.split
        observed: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for positions, held in split.manifest.folds:
            if cost.Schedule(board=board).halt(selected, "quantile intervals"):
                return None
            fit = numpy.asarray(positions)
            evaluate = numpy.asarray(held)
            features = split.features.iloc[fit]
            target = split.target.iloc[fit]
            low, high = quantile.Quantiles(
                lower=self.quantify(board, quantile.LOWER_LEVEL).fit(
                    features, target
                ),
                upper=self.quantify(board, quantile.UPPER_LEVEL).fit(
                    features, target
                ),
            ).corridor(split.features.iloc[evaluate])
            observed.extend(split.target.iloc[evaluate])
            lows.extend(low)
            highs.extend(high)
        if len(observed) < conformal.MIN_CALIBRATION_ROWS:
            return None
        return quantile.Intervals(
            lower=self.quantify(board, quantile.LOWER_LEVEL).fit(
                split.features, split.target
            ),
            upper=self.quantify(board, quantile.UPPER_LEVEL).fit(
                split.features, split.target
            ),
            band=quantile.Band.calibrate(observed, lows, highs),
        )

    def quantify(self, board: engine.Board, level: float) -> Any:
        """Builds an unfitted boosted quantile model on the standard plan.

        Args:
            board: The run's board, holding the plan, task and registry.
            level: The quantile the model predicts.

        Returns:
            The unfitted pipeline.
        """
        partition = board.get(profiling.Partition)
        return preprocessing.Candidate(plan=partition.profile.plan).instantiate(
            board.services.registry.get("hist_gradient_boosting"),
            partition.task,
            board.services.spec.validation.seed,
            {"loss": "quantile", "quantile": level},
            featurise=board.get(ingestion.Intake).kind.featurise,
        )

    def gauge(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
    ) -> Uncertainty:
        """Measures the coverage of the bundle's intervals on the test rows.

        Measures nothing without held-out test rows, or, on record, when
        the measurement (`cost.GAUGE_COLUMN` per feature column: the
        bundle validates every column of the rows it predicts) would not
        end with the certification still to come left
        (`cost.Schedule.seal`). The quantile coverage curve is measured when
        the bundle has quantile models; the coverage report, when one is
        measured, is written with its event.

        Args:
            board: The run's board, holding the test rows and the claim.
            bundle: The model bundle, holding its conformal and quantile
                evidence; read only.

        Returns:
            The bundle's uncertainty evidence with what was measured.
        """
        bare = Uncertainty(conformal=bundle.conformal, quantile=bundle.quantile)
        rows = board.get(assessment.Exam).rows
        if rows is None:
            return bare
        held = bundle.conformal is not None or bundle.quantile is not None
        reason = held and board.services.governor.overdue(
            cost.GAUGE_COLUMN * cost.Schedule(board=board).width(),
            cost.Schedule(board=board).seal(built=True),
        )
        if reason:
            board.journal.forgo("coverage measurement", reason)
            return bare
        curve = (
            bundle.quantile.covering(*rows, scoring.COVERAGE_LEVELS)
            if bundle.quantile is not None
            else None
        )
        # Each declared slice column becomes a label series aligned with
        # the test rows: a numeric column with many values is banded at
        # quantiles of the development rows, any other keeps its values as
        # text, and a column the rows lack maps to None.
        split = board.get(profiling.Partition).split
        released = rows[0]
        slices = {
            column: (
                coverage_slices.Column(
                    values=released[column],
                    reference=split.features.get(column),
                ).bucket()
                if column in released.columns
                else None
            )
            for column in scoring.Appraisal(board=board).slicers()
        }
        measured = coverage_run.Served.report(
            bundle,
            *rows,
            scoring.COVERAGE_LEVELS,
            digest=board.get(examination.Decision).claim,
            slices=slices,
        )
        if measured is not None:
            board.journal.write("coverage_report.json", measured)
            board.journal.emit(
                "coverage.reported",
                "coverage of the stored intervals or sets was measured "
                "on the final test rows",
                ("coverage_report.json",),
                {"methods": sorted(measured["methods"])},
            )
        return dataclasses.replace(bare, curve=curve, report=measured)
