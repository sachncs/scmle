"""The minimum-run gate refuses up front only at the point estimate.

Preparation's estimate is an upper prediction bound. A run whose minimum
fits at the point estimate goes on to measured preparation; only a run
that cannot fit even there is refused before any work
(plan/claims/c14.md, cause 1).
"""

import logging

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import metrics
from scmle.evaluation import selection
import scmle.models.registry
from scmle.pipeline import engine
from scmle.pipeline import pricing
from scmle.pipeline import services
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import reservation
from scmle.runtime import budget
from scmle.runtime import limits

# Bioresponse (OpenML 4134) and arcene (41157) as C14 ran them: rows,
# feature columns and classes.
BIORESPONSE = (3751, 1776, 2)
ARCENE = (100, 10000, 2)
# A long narrow table whose point estimate alone overruns the budget; its
# smallest-budget search is quick, unlike arcene's 10,000 columns.
LONG = (150_000, 20, 2)
SECONDS = 30.0


class TestPoint:
    """The point estimate never exceeds the bound."""

    @pytest.mark.parametrize(
        "shape",
        [BIORESPONSE, ARCENE, LONG, (200, 4, 2), (4000, 300, 26)],
    )
    @pytest.mark.parametrize("seconds", [10.0, SECONDS, 1800.0])
    def test_the_point_is_under_the_bound(self, shape, seconds):
        point = pricing.Price.point(*shape, seconds)
        assert 0.0 < point <= pricing.Price.estimate(*shape, seconds)

    def test_the_rest_is_the_fit_without_its_margin(self):
        rows, columns = BIORESPONSE[:2]
        upper = pricing.Price.estimate(*BIORESPONSE, SECONDS)
        point = pricing.Price.point(*BIORESPONSE, SECONDS)
        fit = (
            pricing.Price(rows=rows, columns=columns).rest()
            / pricing.REST_MARGIN
        )
        assert (
            upper - point
            >= pricing.Price(rows=rows, columns=columns).rest() - fit
        )


class TestAdmit:
    """`Reserve.admit` defers to measured preparation when only the bound refuses."""

    def reserve(self, shape):
        made = budget.Reserve(SECONDS)
        made.provision(*shape, pricing.Price.estimate)
        return made

    def test_bioresponse_is_refused_by_the_bound_alone(self, caplog):
        reserve = self.reserve(BIORESPONSE)
        with pytest.raises(errors.BlockedError):
            reserve.admit()
        point = pricing.Price.point(*BIORESPONSE, SECONDS)
        with caplog.at_level(logging.INFO, logger=budget.__name__):
            reserve.admit(central=point)
        assert "point estimate" in caplog.text

    def test_arcene_overruns_even_at_the_point(self):
        reserve = self.reserve(ARCENE)
        point = pricing.Price.point(*ARCENE, SECONDS)
        assert reserve.minimum(point) > SECONDS

    def test_a_table_the_point_overruns_is_refused(self):
        reserve = self.reserve(LONG)
        point = pricing.Price.point(*LONG, SECONDS)
        with pytest.raises(errors.BlockedError) as caught:
            reserve.admit(central=point)
        details = caught.value.details
        assert details["estimate_seconds"] == round(reserve.minimum(point), 2)
        assert details["smallest_budget_seconds"] == reserve.smallest()

    def test_measured_preparation_ignores_the_point(self):
        reserve = self.reserve(BIORESPONSE)
        with pytest.raises(errors.BlockedError):
            reserve.admit(SECONDS, central=0.0)


class TestReservation:
    """The stage admits on the point estimate of the kind's cost."""

    def board(self, seconds):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=200), "y": rng.integers(0, 2, 200)}
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="memory.csv", target="y"),
            resources=tasks.Resources(budget=seconds),
        )
        given = services.Services(
            spec=spec,
            registry=scmle.models.registry.Catalog.stock(),
            catalog=metrics.CATALOG,
            policy=selection.Averager(spec.selection),
            governor=limits.Governor(spec.resources, 0.0),
            frame=frame,
        )
        board = engine.Board.start(given)
        ingestion.Ingest().execute(board)
        return board

    def shaped(self, monkeypatch, shape):
        monkeypatch.setattr(
            reservation.cost.Schedule, "dimensions", lambda *ignored: shape
        )

    def test_a_table_only_the_bound_refuses_is_admitted(self, monkeypatch):
        board = self.board(int(SECONDS))
        self.shaped(monkeypatch, BIORESPONSE)
        made = reservation.Reservation().execute(board)
        assert made.governor.reserve.shape == BIORESPONSE

    def test_a_table_the_point_refuses_is_refused_up_front(self, monkeypatch):
        board = self.board(int(SECONDS))
        self.shaped(monkeypatch, LONG)
        with pytest.raises(errors.BlockedError, match="smallest budget"):
            reservation.Reservation().execute(board)
