"""Prediction intervals and sets with a stated coverage."""

import abc
from collections.abc import Sequence
import logging
import pathlib
from typing import Any
from typing import ClassVar
from typing import TypeVar

import numpy
import pandas

from scmle.artifacts.bundle import core
from scmle.contracts import errors
from scmle.evaluation import cv_plus
from scmle.evaluation import shift_weights
import scmle.evaluation.conformal
import scmle.inference.mapping

Kind = TypeVar("Kind", bound=scmle.evaluation.conformal.Calibrator)

logger = logging.getLogger(__name__)


class Method(abc.ABC):
    """How an interval is drawn around a regression prediction.

    Each subclass registers under its `name`, the `method` argument of
    `Intervals.interval` that selects it.

    Attributes:
        bundle: The bundle whose predictions the interval surrounds.
        shift: Whether the interval is weighted for covariate shift
            (`shiftable` methods only).
    """

    registry: ClassVar[dict[str, type["Method"]]] = {}
    name: ClassVar[str] = ""
    shiftable: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a method under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Method.registry[cls.name] = cls

    def __init__(self, bundle: "Intervals", shift: bool) -> None:
        """Binds the bundle.

        Args:
            bundle: The bundle whose predictions the interval surrounds.
            shift: Whether the interval is weighted for covariate shift.
        """
        self.bundle = bundle
        self.shift = shift

    @classmethod
    def choose(cls, name: str, shift: bool) -> type["Method"]:
        """Finds the method a name selects.

        Args:
            name: The method's name.
            shift: Whether a shift-weighted interval is asked for.

        Returns:
            The method's class.

        Raises:
            ArtifactError: For an unknown name, or a shift-weighted interval
                of a method that has none.
        """
        found = cls.registry.get(name)
        if shift and (found is None or not found.shiftable):
            logger.debug("refused a shift-weighted %s interval", name)
            raise errors.ArtifactError(
                "shift-weighted intervals exist for the 'residual' method only"
            )
        if found is None:
            logger.debug("refused the unknown interval method %s", name)
            raise errors.ArtifactError(
                f"unknown interval method '{name}'; use 'residual', "
                "'quantile' or 'cv_plus'"
            )
        return found

    @abc.abstractmethod
    def bounds(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float,
        mapping: scmle.inference.mapping.Mapper | None,
    ) -> pandas.DataFrame:
        """Returns the interval of every row.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            Columns `prediction`, `lower` and `upper`.
        """


class Residual(Method):
    """A margin of the same width everywhere, from conformal residuals."""

    name = "residual"
    shiftable = True

    def bounds(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float,
        mapping: scmle.inference.mapping.Mapper | None,
    ) -> pandas.DataFrame:
        """Returns the residual interval, shift-weighted with `shift`.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            Columns `prediction`, `lower` and `upper`.

        Raises:
            ArtifactError: Without a regression conformal calibration, or
                with `shift` and no shift weights attached.
        """
        bundle = self.bundle
        calibrator = bundle.require(scmle.evaluation.conformal.Regression)
        if self.shift:
            return self.reweight(calibrator, data, coverage, mapping)
        predictions = numpy.asarray(bundle.predict(data, mapping), dtype=float)
        lower, upper = calibrator.interval(predictions, coverage)
        return pandas.DataFrame(
            {"prediction": predictions, "lower": lower, "upper": upper}
        )

    def reweight(
        self,
        calibrator: scmle.evaluation.conformal.Regression,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float,
        mapping: scmle.inference.mapping.Mapper | None,
    ) -> pandas.DataFrame:
        """Computes weighted conformal intervals with the stored shift weights.

        Args:
            calibrator: The regression conformal calibrator.
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            Columns `prediction`, `lower` and `upper`.

        Raises:
            ArtifactError: If no shift weights are attached.
        """
        bundle = self.bundle
        if bundle.weights is None:
            raise errors.ArtifactError(
                "this bundle has no shift weights; call tilt"
            )
        frame = bundle.prepare(data, mapping)
        predictions = numpy.asarray(bundle.pipeline.predict(frame), dtype=float)
        lower, upper = calibrator.reweight(
            predictions,
            bundle.weights.weights.calibration,
            bundle.weights.test(frame),
            coverage,
        )
        return pandas.DataFrame(
            {"prediction": predictions, "lower": lower, "upper": upper}
        )


class Quantile(Method):
    """Conformalized quantile regression: the width follows the row."""

    name = "quantile"

    def bounds(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float,
        mapping: scmle.inference.mapping.Mapper | None,
    ) -> pandas.DataFrame:
        """Returns the quantile interval, widened to hold the prediction.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            Columns `prediction`, `lower` and `upper`.

        Raises:
            ArtifactError: If the bundle has no quantile calibration.
        """
        bundle = self.bundle
        if bundle.quantile is None:
            raise errors.ArtifactError(
                "this bundle has no quantile calibration"
            )
        frame = bundle.prepare(data, mapping)
        lower, upper = bundle.quantile.interval(frame, coverage)
        predictions = numpy.asarray(bundle.pipeline.predict(frame), dtype=float)
        return pandas.DataFrame(
            {
                "prediction": predictions,
                "lower": numpy.minimum(lower, predictions),
                "upper": numpy.maximum(upper, predictions),
            }
        )


class Jackknife(Method):
    """The CV+ interval from the stored fold models."""

    name = "cv_plus"

    def bounds(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float,
        mapping: scmle.inference.mapping.Mapper | None,
    ) -> pandas.DataFrame:
        """Returns the CV+ interval from the stored fold models.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.

        Returns:
            Columns `prediction`, `lower` and `upper`.

        Raises:
            ArtifactError: If the bundle has no CV+ fold models.
        """
        bundle = self.bundle
        if bundle.plus is None:
            raise errors.ArtifactError(
                "this bundle has no CV+ fold models; the run stores them "
                "for regression with fewer than "
                f"{cv_plus.MIN_ROWS_FOR_SPLIT} calibration rows "
                "held out once each (see the cv_plus.skipped event)"
            )
        frame = bundle.prepare(data, mapping)
        lower, upper = bundle.plus.interval(frame, coverage)
        predictions = numpy.asarray(bundle.pipeline.predict(frame), dtype=float)
        return pandas.DataFrame(
            {"prediction": predictions, "lower": lower, "upper": upper}
        )


class Intervals(core.Core):
    """Prediction intervals and sets from the stored calibration."""

    def interval(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float = scmle.evaluation.conformal.DEFAULT_COVERAGE,
        mapping: scmle.inference.mapping.Mapper | None = None,
        method: str = Residual.name,
        shift: bool = False,
    ) -> pandas.DataFrame:
        """Returns prediction intervals with a stated coverage (regression).

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows the interval should contain.
            mapping: Explicit column-name policy; exact names if omitted.
            method: `residual` for a margin of the same width everywhere, or
                `quantile` for conformalized quantile regression, whose
                width follows how noisy each row's neighbourhood is, or
                `cv_plus` for the CV+ interval from the stored fold models
                (kept only when the run had fewer than 1000 calibration rows,
                each held out in exactly one fold, and the models are small
                enough). `quantile` bounds are widened to include the point
                prediction.
            shift: Use the weighted conformal interval for covariate shift
                with the weights attached by `tilt`
                (`residual` method only). The ratio is estimated, so the
                coverage is approximate; a limit is infinite where the
                calibration weight cannot reach `coverage`.

        Returns:
            Columns `prediction`, `lower` and `upper`.

        Raises:
            ArtifactError: For classification models, unknown methods, or
                bundles saved without the needed calibration.
        """
        kind = Method.choose(method, shift)
        return kind(self, shift).bounds(data, coverage, mapping)

    def tilt(
        self,
        calibration_rows: pandas.DataFrame,
        target_rows: pandas.DataFrame,
        columns: Sequence[str] | None = None,
        clip: float = shift_weights.DEFAULT_CLIP,
    ) -> shift_weights.Weights:
        """Estimates and stores likelihood ratios for weighted conformal.

        A discriminator is fitted between the calibration rows and the target
        rows. An effective sample size that is too small refuses the weights
        with `RefusedError` (a `ValueError`, not an `ArtifactError`)
        and none are stored.

        Args:
            calibration_rows: The rows the stored conformal scores came from, in
                score order (development rows in the order of the held-out
                positions of the split's folds).
            target_rows: Unlabeled rows of the population to predict for.
            columns: Numeric feature columns for the discriminator; all numeric
                schema features if omitted.
            clip: Upper bound on the ratio.

        Returns:
            The stored weights (also kept on the bundle and saved with it).

        Raises:
            ArtifactError: Without a regression conformal calibration, on a row
                count that differs from the stored scores, or on columns that
                are not numeric features of the schema.
        """
        calibrator = self.require(scmle.evaluation.conformal.Regression)
        if len(calibration_rows) != len(calibrator.scores):
            raise errors.ArtifactError(
                f"{len(calibration_rows)} calibration rows given but "
                f"{len(calibrator.scores)} conformal scores are stored"
            )
        chosen = tuple(
            columns
            if columns is not None
            else (
                c
                for c in self.features
                if pandas.api.types.is_numeric_dtype(calibration_rows[c])
            )
        )
        if not chosen or any(
            c not in self.features
            or not pandas.api.types.is_numeric_dtype(calibration_rows[c])
            for c in chosen
        ):
            raise errors.ArtifactError(
                "shift weights need numeric feature columns of the schema"
            )
        found = shift_weights.Ratios.weigh(
            calibration_rows[list(chosen)].to_numpy(float),
            target_rows[list(chosen)].to_numpy(float),
            clip,
        )
        self.weights = shift_weights.Weights(weights=found, columns=chosen)
        return self.weights

    def sets(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        coverage: float = scmle.evaluation.conformal.DEFAULT_COVERAGE,
        mapping: scmle.inference.mapping.Mapper | None = None,
        conditional: str | None = None,
    ) -> list[list[Any]]:
        """Returns prediction sets with a stated coverage (classification).

        Regression models, or bundles saved without conformal scores, raise
        `ArtifactError`. An unknown `conditional` mode or a coverage outside
        (0, 1) raises `ValueError` from the calibrator.

        Args:
            data: DataFrame or path to a supported tabular dataset.
            coverage: Share of new rows whose true label the set contains.
            mapping: Explicit column-name policy; exact names if omitted.
            conditional: `None` for a pooled margin (coverage on average over
                classes) or `class` for one margin per true class (coverage
                within each class). A class with too few calibration rows is
                kept in every set.

        Returns:
            For each row the labels that cannot be ruled out.
        """
        calibrator = self.require(scmle.evaluation.conformal.Classification)
        return calibrator.sets(
            self.predict_proba(data, mapping), coverage, conditional
        )

    def require(self, kind: type[Kind]) -> Kind:
        """Returns the calibrator of the right kind or explains its absence.

        Args:
            kind: `conformal.Regression` or `conformal.Classification`.

        Returns:
            The conformal calibrator.

        Raises:
            ArtifactError: If the bundle has no calibrator of that kind (the run
                skips it when the time budget is spent or too few held-out rows
                exist).
        """
        if not isinstance(self.conformal, kind):
            raise errors.ArtifactError(
                f"this bundle has no {kind.kind} conformal calibration; the "
                "run skips it when the time budget is spent or too few "
                "held-out rows exist (see the conformal.skipped event in "
                "events.jsonl)"
            )
        return self.conformal
