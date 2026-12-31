"""Rolling-origin, horizon-aware evaluation of forecast families on panels.

A forecast is judged where it will be used: from an origin, on the steps
after it, having seen only what came before. `Rolling.origins` places the
origins back from the end of the panel one stride apart (by default one horizon,
so the evaluated windows do not overlap); at each origin every family is
fitted afresh on the history and forecasts each series `horizon` rows
ahead (Tashman 2000, "Out-of-sample tests of forecasting accuracy", IJF
16:437-450).

Each step is scored by its mean absolute error and by MASE, the error over
the series' in-sample naive error on the history before the origin
(Hyndman and Koehler 2006, the scale of `proper_scores.Observed.mase`; the
seasonal naive error when a period is given). A series whose history never
changes has no such scale: it counts in the error, is counted in `undefined`,
and is left out of MASE only. Each family is compared with the baseline over
the (origin, series) pairs by a one-sided Wilcoxon signed-rank test.

A backtest may be given a check, asked before each origin whether the next
one may start; when it gives a reason the backtest stops there and records
the origins it planned, the ones it scored and why it stopped, so a partial
backtest never reads as a full one.
"""

from collections.abc import Callable
from collections.abc import Sequence
import copy
import dataclasses
import json
import logging
import math
import time
from typing import Any
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models.forecast import families
from scmle.models.forecast.panel import Panel

logger = logging.getLogger(__name__)

ALPHA = 0.05
"""One-sided error rate at which a family is said to beat the baseline."""

PAIRS = math.ceil(math.log2(1 / ALPHA))
"""Fewest non-tied (origin, series) pairs a comparison needs: the smallest
one-sided p-value the exact signed-rank test can give `n` pairs is `2**-n`,
which is below `ALPHA` only from `n = ceil(log2(1 / ALPHA)) = 5` on. With
fewer the comparison is left unassessed (None), never called a loss."""

HISTORY = 2
"""Fewest time points before the first origin: a naive scale needs one
change, so two values."""

Check = Callable[[Sequence[float]], str | None]
"""Asked before each origin with the seconds each earlier origin took; a
reason it returns stops the backtest there."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    """One family's backtest.

    Attributes:
        name: The family.
        mae: Mean absolute error at each step ahead.
        mase: Mean scaled error at each step ahead (NaN when no pair at the
            step has a scale).
        overall: Mean scaled error over every step.
        pvalue: One-sided Wilcoxon p-value that the family's per-pair error
            is below the baseline's; None for the baseline itself or with
            fewer than `PAIRS` non-tied pairs.
        beats: Whether `pvalue` is below `ALPHA`; None when unassessed.
    """

    name: str
    mae: tuple[float, ...]
    mase: tuple[float, ...]
    overall: float
    pvalue: float | None
    beats: bool | None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rolling:
    """Rolling origins over one panel, `horizon` rows ahead.

    Attributes:
        panel: The full panel.
        horizon: Rows forecast ahead from each origin.
        period: Rows per season for the naive scale, or None.
    """

    panel: Panel
    horizon: int
    period: int | None = None

    def origins(self, count: int, stride: int | None = None) -> numpy.ndarray:
        """Places the forecast origins back from the end of the panel.

        Args:
            count: Origins wanted.
            stride: Time points between origins; None uses `horizon`.

        Returns:
            `count` times of the panel, oldest first; the latest leaves
            `horizon` later time points to score.

        Raises:
            BlockedError: If the panel has fewer than
                `horizon + (count - 1) * stride + HISTORY` time points.
        """
        moments = self.panel.moments()
        step = stride or self.horizon
        needed = self.horizon + (count - 1) * step + HISTORY
        if len(moments) < needed:
            logger.debug(
                "refused backtest: %d time points, %d needed",
                len(moments),
                needed,
            )
            raise errors.BlockedError(
                f"{count} origins {step} apart with a horizon of "
                f"{self.horizon} needs {needed} time points; the panel has "
                f"{len(moments)}: use fewer origins (validation.folds) or a "
                "shorter horizon"
            )
        last = len(moments) - 1 - self.horizon
        return moments[[last - k * step for k in reversed(range(count))]]

    def spread(self, values: numpy.ndarray) -> float:
        """The in-sample (seasonal) naive mean absolute error of a history.

        Args:
            values: The history.

        Returns:
            The mean absolute difference of values `period` rows apart (one
            row apart without a period or with too short a history); NaN
            with fewer than two values.
        """
        period = self.period
        lag = period if period and len(values) > period else 1
        if len(values) <= lag:
            return math.nan
        return float(numpy.abs(values[lag:] - values[:-lag]).mean())

    def pad(self, values: numpy.ndarray) -> numpy.ndarray:
        """A forecast or actual stretched to `horizon` entries with NaN.

        Args:
            values: The forecast or actual values.

        Returns:
            The first `horizon` values, NaN after the last one given.
        """
        found = numpy.full(self.horizon, numpy.nan)
        found[: len(values)] = values[: self.horizon]
        return found

    def table(self, rows: list[numpy.ndarray]) -> numpy.ndarray:
        """The per-pair errors as one table, `horizon` columns even if empty.

        Args:
            rows: One array of `horizon` errors per pair.

        Returns:
            The rows stacked, or an empty `(0, horizon)` table.
        """
        return numpy.vstack(rows) if rows else numpy.empty((0, self.horizon))

    def gather(
        self,
        moments: numpy.ndarray,
        models: Sequence[families.Forecaster],
        check: Check | None = None,
    ) -> tuple[dict[str, list[numpy.ndarray]], numpy.ndarray, int, str | None]:
        """Forecasts from every origin and records each pair's misses.

        Args:
            moments: The origins.
            models: The families, each refitted on a copy at every origin.
            check: Asked before each origin with the seconds each earlier
                origin took; a reason it returns stops the backtest there.
                None never stops.

        Returns:
            Family name to one array of `horizon` absolute errors per
            (origin, series) pair (NaN where no actual exists), each pair's
            naive scale on the history before its origin, the origins
            scored, and why the check stopped the rest (None when every
            origin was scored).

        Raises:
            BlockedError: If a family cannot learn from the history before
                an origin (its fit raised DataError, for example too few
                rows for a boosting step): the panel is too short to
                backtest it.
        """
        misses: dict[str, list[numpy.ndarray]] = {m.name: [] for m in models}
        scales: list[float] = []
        seconds: list[float] = []
        for moment in moments:
            reason = None if check is None else check(tuple(seconds))
            if reason is not None:
                logger.info("backtest stopped before an origin: %s", reason)
                return misses, numpy.asarray(scales), len(seconds), reason
            started = time.monotonic()
            past = self.panel.history(moment)
            truth = self.panel.ahead(moment, self.horizon)
            guesses = []
            for model in models:
                try:
                    fitted = copy.deepcopy(model).fit(past, self.horizon)
                except errors.DataError as exc:
                    raise errors.BlockedError(
                        f"at origin {moment}: {exc}"
                    ) from exc
                guesses.append(fitted.predict())
            for key, values in past.series().items():
                actual = self.pad(truth[key])
                scales.append(self.spread(values))
                for model, guess in zip(models, guesses, strict=True):
                    misses[model.name].append(
                        numpy.abs(actual - self.pad(guess[key]))
                    )
            seconds.append(time.monotonic() - started)
        return misses, numpy.asarray(scales), len(seconds), None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Spec:
    """The forecast backtest a project configuration describes.

    Attributes:
        config: The project configuration.
    """

    config: tasks.Config

    def contenders(self) -> list[families.Forecaster]:
        """The forecast families the configuration describes.

        Returns:
            The seasonal-naive baseline with `data.seasonal_period`, simple
            exponential smoothing, and lag boosting with `data.forecast_lags`
            and `data.forecast_windows` (else the family defaults), the
            period and `validation.seed`.

        Raises:
            InputError: If a lag, window or period is out of range.
        """
        data = self.config.data
        period = data.period
        return [
            families.Seasonal(period),
            families.Smoothing(),
            families.Boosted(
                lags=data.lags or families.LAGS,
                windows=data.windows or families.WINDOWS,
                period=period,
                seed=self.config.validation.seed,
            ),
        ]

    def spacing(self, built: Panel) -> int | None:
        """Time points between origins from `validation.horizon_rows`.

        The rolling splitter counts `horizon_rows` in rows of the whole
        table, every series' rows together, while origins are counted in
        time points; one time point holds a row of each series, so the rows
        are divided by the number of series.

        Args:
            built: The panel.

        Returns:
            `horizon_rows // series` (at least 1), or None (one horizon)
            when `horizon_rows` is not set.
        """
        rows = self.config.validation.horizon
        if rows is None:
            return None
        return max(1, rows // max(1, len(built.series())))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Backtest:
    """A rolling-origin comparison of forecast families.

    Attributes:
        horizon: Rows forecast ahead from each origin.
        origins: The origins, oldest first, as text.
        entities: Series in the panel.
        baseline: The family the others are compared with.
        counts: Forecasts scored at each step (pairs with an actual value).
        undefined: (origin, series) pairs with no naive scale, scored by
            MAE only.
        scores: One score per family, in the order given, over the origins
            scored.
        planned: Origins the backtest was asked for; more than `origins`
            when it stopped early.
        halted: Why it stopped before the last planned origin, or None.
    """

    horizon: int
    origins: tuple[str, ...]
    entities: int
    baseline: str
    counts: tuple[int, ...]
    undefined: int
    scores: tuple[Score, ...]
    planned: int
    halted: str | None

    def complete(self) -> bool:
        """Whether every planned origin was scored.

        Returns:
            True when nothing halted it and every planned origin is scored.
        """
        return self.halted is None and len(self.origins) == self.planned

    def best(self) -> str | None:
        """The family with the lowest overall scaled error.

        Returns:
            Its name, ties going to the earlier family; None when no origin
            was scored.
        """
        if not self.origins:
            return None
        return min(self.scores, key=lambda s: s.overall).name

    def serialize(self) -> str:
        """The backtest as JSON, with `best` and `complete` added.

        Returns:
            Every field of the backtest, an undefined (NaN) error written as
            null.
        """
        extra = {"best": self.best(), "complete": self.complete()}
        return json.dumps(
            self.finite({**dataclasses.asdict(self), **extra}),
            indent=2,
            allow_nan=False,
        )

    @staticmethod
    def finite(value: Any) -> Any:
        """A JSON-ready value with every NaN or infinite float made None.

        Args:
            value: A mapping, sequence or scalar from `dataclasses.asdict`.

        Returns:
            The same structure, lists in place of tuples.
        """
        if isinstance(value, dict):
            return {key: Backtest.finite(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [Backtest.finite(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    @staticmethod
    def compare(mine: numpy.ndarray, theirs: numpy.ndarray) -> float | None:
        """One-sided signed-rank p-value that `mine` is below `theirs`.

        Args:
            mine: Per-pair errors of a family.
            theirs: Per-pair errors of the baseline.

        Returns:
            The p-value, or None with fewer than `PAIRS` non-tied finite
            pairs.
        """
        gaps = mine - theirs
        gaps = gaps[numpy.isfinite(gaps) & (gaps != 0)]
        if len(gaps) < PAIRS:
            return None
        return float(stats.wilcoxon(gaps, alternative="less").pvalue)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples

    @staticmethod
    def mean(values: numpy.ndarray) -> float:
        """Mean of the finite entries.

        Args:
            values: Any array.

        Returns:
            The mean of its finite entries; NaN when there are none.
        """
        finite = values[numpy.isfinite(values)]
        return float(finite.mean()) if len(finite) else math.nan

    @staticmethod
    def averages(table: numpy.ndarray) -> numpy.ndarray:
        """Each pair's mean error over its scored steps.

        Args:
            table: One row of per-step errors per pair.

        Returns:
            The row means over the finite entries; NaN for a row with none.
        """
        counts = numpy.isfinite(table).sum(axis=1)
        totals = numpy.nansum(table, axis=1)
        return numpy.where(
            counts > 0, totals / numpy.maximum(counts, 1), numpy.nan
        )

    @staticmethod
    def choose(
        models: Sequence[families.Forecaster], baseline: str | None
    ) -> tuple[list[str], str]:
        """The family names and the baseline among them.

        Args:
            models: The families.
            baseline: Family compared against; None takes the first.

        Returns:
            The family names, in order, and the baseline's name.

        Raises:
            InputError: If two families share a name or the baseline is not
                one of them.
        """
        names = [model.name for model in models]
        if len(set(names)) != len(names):
            logger.debug("refused backtest: repeated family names")
            raise errors.InputError(
                f"backtest families must be distinct: {names}"
            )
        chosen = baseline or names[0]
        if chosen not in names:
            logger.debug("refused backtest: unknown baseline")
            raise errors.InputError(
                f"baseline '{chosen}' is not one of {names}"
            )
        return names, chosen

    @classmethod
    def roll(
        cls,
        panel: Panel,
        horizon: int,
        models: Sequence[families.Forecaster],
        count: int = 5,
        stride: int | None = None,
        period: int | None = None,
        baseline: str | None = None,
        check: Check | None = None,
    ) -> Self:
        """Rolling-origin backtest of forecast families.

        Args:
            panel: The full panel.
            horizon: Rows forecast ahead from each origin.
            models: The families, each refitted on a copy at every origin.
            count: Origins; 5 by default, so a single series still gives the
                `PAIRS` pairs a comparison needs.
            stride: Time points between origins; None uses `horizon`.
            period: Rows per season for the MASE scale, or None.
            baseline: Family compared against; None takes the first.
            check: Asked before each origin whether it may start
                (`Rolling.gather`); None never stops.

        Returns:
            The per-step errors of each family and its comparison with the
            baseline over the origins scored, with the origins planned and
            why it stopped early, if it did. Stopped before the first
            origin, every error is NaN, no comparison is assessed and `best`
            is None.

        Raises:
            InputError: If two families share a name or the baseline is not
                one of them.
            BlockedError: If the panel is too short for the origins, or for
                a family to learn from the history before an origin.
        """
        names, chosen = cls.choose(models, baseline)
        rolling = Rolling(panel=panel, horizon=horizon, period=period)
        moments = rolling.origins(count, stride)
        misses, scale, done, halted = rolling.gather(moments, models, check)
        usable = numpy.isfinite(scale) & (scale > 0)
        reference = rolling.table(misses[chosen])
        scored = numpy.isfinite(reference)
        scores = []
        for name in names:
            table = rolling.table(misses[name])
            scaled = table[usable] / scale[usable][:, None]
            pvalue = None
            if name != chosen:
                pvalue = cls.compare(
                    cls.averages(table), cls.averages(reference)
                )
            scores.append(
                Score(
                    name=name,
                    mae=tuple(cls.mean(column) for column in table.T),
                    mase=tuple(cls.mean(column) for column in scaled.T),
                    overall=cls.mean(scaled.ravel()),
                    pvalue=pvalue,
                    beats=None if pvalue is None else pvalue < ALPHA,
                )
            )
        return cls(
            horizon=horizon,
            origins=tuple(str(moment) for moment in moments[:done]),
            entities=len(panel.series()),
            baseline=chosen,
            counts=tuple(int(c) for c in scored.sum(axis=0)),
            undefined=int((~usable & scored.any(axis=1)).sum()),
            scores=tuple(scores),
            planned=len(moments),
            halted=halted,
        )

    @classmethod
    def run(
        cls,
        spec: tasks.Config,
        frame: pandas.DataFrame,
        check: Check | None = None,
    ) -> Self:
        """Backtests the forecast families a project configuration describes.

        The panel is `data.group` (entities), `data.time` and the value
        (`data.value`, else the target) of the raw table, before the
        future-value targets are added. The families are
        `Spec.contenders`; the `validation.folds` origins are
        `Spec.spacing` apart (one horizon when `validation.horizon_rows` is
        not set).

        Args:
            spec: The project configuration.
            frame: The raw rows.
            check: Asked before each origin whether it may start
                (`Rolling.gather`); None never stops.

        Returns:
            The backtest, partial if the check stopped it.

        Raises:
            InputError: If the configuration has no time column or horizon.
            DataError: If the panel's columns are unusable.
            BlockedError: If the panel is too short for the origins or for a
                family to learn from the history before an origin.
        """
        data = spec.data
        if not data.time or data.horizon is None:
            logger.debug("refused backtest: no time column or horizon")
            raise errors.InputError(
                "a forecast backtest needs data.time and data.horizon"
            )
        value = data.value or data.target
        built = Panel.build(frame, data.time, value, data.group)
        plan = Spec(config=spec)
        return cls.roll(
            built,
            data.horizon,
            plan.contenders(),
            count=spec.validation.folds,
            stride=plan.spacing(built),
            period=data.period,
            check=check,
        )
