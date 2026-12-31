"""Grouped-temporal and spatial blocked splits: groups and blocks never cross."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.modalities.geospatial import blocks
from scmle.data.splitting.splitters import spatial
from scmle.data.splitting.splitters import splitter
from scmle.data.splitting.splitters import temporal


class TestPanelSplits:
    """The panel splits tests."""

    @staticmethod
    def spec(folds=3, embargo=0, **data):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data),
            validation=tasks.Validation(folds=folds, seed=7, embargo=embargo),
        )

    @staticmethod
    def weeks(groups=12, rows=10):
        """Back-to-back groups of `rows` hourly rows each, in time order."""
        total = groups * rows
        return pandas.DataFrame(
            {
                "x": numpy.arange(total, dtype=float),
                "g": numpy.repeat(numpy.arange(groups), rows),
                "t": pandas.date_range("2024-01-01", periods=total, freq="h"),
                "y": numpy.arange(total, dtype=float) % 3,
            }
        )

    @staticmethod
    def ahead(embargo=0):
        """A three-step forecast over the groups of `weeks`."""
        settings = tasks.Config(
            task="forecast",
            data=tasks.Dataset(
                uri="m", target="y", group="g", time="t", horizon=3
            ),
            validation=tasks.Validation(folds=3, seed=7, embargo=embargo),
        )
        return temporal.Succession(settings, tasks.Task.FORECAST)

    @staticmethod
    def grouped(frame, **options):
        settings = TestPanelSplits.spec(group="g", time="t", **options)
        return temporal.Succession(settings, tasks.Task.REGRESSION).partition(
            frame
        )

    def test_the_registry_offers_both_new_strategies(self):
        assert (
            splitter.Partitioner.strategies["grouped_temporal"]
            is temporal.Succession
        )
        assert (
            splitter.Partitioner.strategies["spatial_block"] is spatial.Tiling
        )

    def test_grouped_temporal_holds_out_the_latest_groups_whole(self):
        part = self.grouped(self.weeks())
        assert part.test.tolist() == list(range(100, 120))
        assert part.development.tolist() == list(range(100))

    def test_grouped_temporal_folds_validate_later_runs_of_groups(self):
        part = self.grouped(self.weeks())
        shapes = [(fit.tolist(), held.tolist()) for fit, held in part.folds]
        assert shapes == [
            (list(range(80)), list(range(80, 100))),
            (list(range(60)), list(range(60, 80))),
            (list(range(30)), list(range(30, 60))),
        ]

    def test_grouped_temporal_never_puts_a_group_on_both_sides(self):
        frame = (
            self.weeks().sample(frac=1.0, random_state=1).reset_index(drop=True)
        )
        part = self.grouped(frame)
        labels = frame["g"].to_numpy()
        times = frame["t"].to_numpy()
        assert not set(labels[part.test]) & set(labels[part.development])
        assert times[part.development].max() < times[part.test].min()
        local = labels[part.development]
        clock = times[part.development]
        for fit, held in part.folds:
            assert not set(local[fit]) & set(local[held])
            assert clock[fit].max() < clock[held].min()

    def test_grouped_temporal_leaves_out_rows_that_overlap_the_test_window(
        self,
    ):
        frame = self.weeks()
        # Group 3 also has a row stamped inside the test window.
        frame.loc[35, "t"] = frame.loc[110, "t"] + pandas.Timedelta(minutes=30)
        part = self.grouped(frame)
        assert 35 not in part.development.tolist()
        assert 35 not in part.test.tolist()
        assert len(part.development) == 99
        assert any("1 row(s) of development groups" in n for n in part.notes)

    def test_grouped_temporal_embargo_trims_the_latest_training_rows(self):
        part = self.grouped(self.weeks(), embargo=4)
        assert part.development.tolist() == list(range(96))
        assert part.folds[-1][0].tolist() == list(range(26))

    def test_grouped_temporal_embargoes_a_horizon_of_one_series_for_back_to_back_groups(
        self,
    ):
        strategy = self.ahead()
        assert strategy.concurrency(self.weeks()) == 1
        assert strategy.embargo(self.weeks()) == 3
        part = strategy.partition(self.weeks())
        assert part.development.tolist() == list(range(97))
        shapes = [(fit.tolist(), held.tolist()) for fit, held in part.folds]
        assert shapes == [
            (list(range(77)), list(range(80, 97))),
            (list(range(57)), list(range(60, 80))),
            (list(range(27)), list(range(30, 60))),
        ]

    def test_grouped_temporal_embargo_counts_groups_running_at_once(self):
        lines = self.weeks()
        frame = pandas.concat(
            [lines, lines.assign(g=lines["g"] + 100)], ignore_index=True
        )
        strategy = self.ahead(embargo=4)
        assert strategy.concurrency(frame) == 2
        assert strategy.embargo(frame) == 6

    def test_grouped_temporal_keeps_the_configured_embargo_when_it_is_larger(
        self,
    ):
        assert self.ahead(embargo=4).embargo(self.weeks()) == 4

    def test_the_timed_strategies_include_grouped_temporal(self):
        assert {"temporal", "rolling", "grouped_temporal"} == splitter.TIMED

    def test_grouped_temporal_refuses_too_few_groups(self):
        with pytest.raises(
            errors.BlockedError, match="needs at least 5 groups"
        ):
            self.grouped(self.weeks(groups=4))

    def test_grouped_temporal_needs_its_columns(self):
        settings = self.spec(time="t")
        strategy = temporal.Succession(settings, tasks.Task.REGRESSION)
        with pytest.raises(errors.BlockedError, match=r"data\.group\b"):
            strategy.partition(self.weeks())

    def test_grouped_temporal_refuses_missing_groups(self):
        frame = self.weeks().astype({"g": "float"})
        frame.loc[3, "g"] = numpy.nan
        with pytest.raises(errors.BlockedError, match="missing values"):
            self.grouped(frame)

    def test_the_splitter_applies_grouped_temporal_end_to_end(self):
        settings = self.spec(group="g", time="t")
        settings = settings.model_copy(
            update={
                "validation": settings.validation.model_copy(
                    update={"strategy": "grouped_temporal"}
                )
            }
        )
        chosen = splitter.Splitter(settings, tasks.Task.REGRESSION)
        split = chosen.split(self.weeks())
        assert split.manifest.strategy == "grouped_temporal"
        assert split.manifest.entities is None
        assert len(split.manifest.test) == 20
        assert len(split.manifest.folds) == 3

    @staticmethod
    def field(names, rows=600, seed=0):
        """Points on a 1000 x 1000 square with a smooth spatial label."""
        rng = numpy.random.default_rng(seed)
        east = rng.uniform(0, 1000, rows)
        north = rng.uniform(0, 1000, rows)
        label = numpy.sin(east / 150) + numpy.cos(north / 150)
        return pandas.DataFrame(
            {
                names[0]: east,
                names[1]: north,
                "f": rng.normal(size=rows),
                "y": label + rng.normal(scale=0.1, size=rows),
            }
        )

    @staticmethod
    def tiled(folds=4):
        return spatial.Tiling(
            TestPanelSplits.spec(folds=folds), tasks.Task.REGRESSION
        )

    def test_spatial_blocks_keep_every_block_on_one_side(self):
        frame = self.field(names=("easting", "northing"))
        strategy = self.tiled()
        part = strategy.partition(frame)
        points = frame[["easting", "northing"]].to_numpy()
        side = strategy.side(frame)
        places = blocks.Blocks(points=points).label(side)
        assert not set(places[part.test]) & set(places[part.development])
        local = places[part.development]
        validated = numpy.concatenate([fold[1] for fold in part.folds])
        assert sorted(validated.tolist()) == list(range(len(part.development)))
        assert len(part.folds) == 4
        for fit, held in part.folds:
            assert not set(local[fit]) & set(local[held])
            assert len(fit) + len(held) == len(part.development)

    def test_spatial_block_side_is_derived_from_the_label(self):
        frame = self.field(names=("easting", "northing"))
        points = frame[["easting", "northing"]].to_numpy()
        gram = blocks.Variogram.estimate(
            points, blocks.Variogram.columns(frame["y"], False), 7
        )
        expected = blocks.Blocks(points=points).design(gram, 5)[0]
        assert self.tiled().side(frame) == expected
        assert expected >= 100.0

    def test_spatial_blocks_hold_at_least_the_test_share(self):
        frame = self.field(names=("longitude", "latitude"))
        part = self.tiled().partition(frame)
        assert len(part.test) >= round(0.2 * len(frame))
        assert len(part.test) + len(part.development) == len(frame)
        assert part.notes[0].startswith("spatial blocks of side ")

    def test_spatial_blocks_find_coordinates_by_name_ignoring_case(self):
        frame = self.field(names=("Lon", "Lat"))
        assert self.tiled().columns(frame) == ("Lon", "Lat")

    def test_spatial_blocks_never_take_the_target_as_a_coordinate(self):
        frame = self.field(names=("x", "northing")).rename(
            columns={"northing": "z"}
        )
        with pytest.raises(errors.BlockedError, match="coordinate columns"):
            self.tiled().partition(frame)

    def test_spatial_blocks_refuse_a_frame_without_coordinates(self):
        frame = self.field(names=("a", "b"))
        with pytest.raises(errors.BlockedError, match="coordinate columns"):
            self.tiled().partition(frame)

    def test_spatial_blocks_refuse_missing_coordinates(self):
        frame = self.field(names=("lng", "lat"))
        frame.loc[4, "lat"] = numpy.nan
        with pytest.raises(errors.BlockedError, match="missing or non-numeric"):
            self.tiled().partition(frame)

    def test_spatial_blocks_refuse_too_few_places(self):
        frame = pandas.DataFrame(
            {"lon": [0.0, 0.0, 1.0] * 4, "lat": [0.0, 1.0, 1.0] * 4, "y": 1.0}
        )
        with pytest.raises(errors.BlockedError, match="distinct places"):
            self.tiled().partition(frame)

    def test_the_splitter_applies_spatial_block_end_to_end(self):
        frame = self.field(names=("lon", "lat"))
        frame["y"] = numpy.where(frame["y"] > 0, "high", "low")
        settings = self.spec(folds=4)
        settings = settings.model_copy(
            update={
                "validation": settings.validation.model_copy(
                    update={"strategy": "spatial_block"}
                )
            }
        )
        split = splitter.Splitter(settings, tasks.Task.BINARY).split(frame)
        manifest = split.manifest
        assert manifest.strategy == "spatial_block"
        assert manifest.entities is None
        assert len(manifest.folds) == 4
        points = frame[["lon", "lat"]].to_numpy()
        strategy = spatial.Tiling(settings, tasks.Task.BINARY)
        places = blocks.Blocks(points=points).label(strategy.side(frame))
        tested = set(places[list(manifest.test)])
        assert not tested & set(places[list(manifest.training)])
        assert len(manifest.test) + len(manifest.training) == len(frame)
