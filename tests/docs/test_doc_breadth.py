"""Guarantees of docs/BREADTH.md and its site pages that no test enforced.

The same statements appear in website/src/learn/breadth.html,
website/src/pages/docs/modalities.astro and capabilities.astro; each test
names every line it enforces.
"""

import re
import shutil
import tracemalloc
import types

import numpy
import pandas
import pytest

from scmle.api import project
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.modalities.geospatial import blocks
import scmle.data.modalities.geospatial.picture
from scmle.data.splitting.splitters import spatial
from scmle.data.splitting.splitters import temporal
from scmle.pipeline import suite
from scmle.pipeline.kinds import geospatial
from scmle.pipeline.kinds import raster
from scmle.pipeline.kinds import video
from scmle.pipeline.stages import summary
from tests.property import test_media_split_properties
from tests.unit import test_kind_audio
from tests.unit import test_kind_raster
from tests.unit import test_media_kinds

TILE = 100.0
"""Side of one test tile in CRS units (`test_kind_raster.grid`)."""

BLOCK = 7 * TILE
"""Side of a raster block: `raster.Raster.span(0.2)` tiles of the default locked
share."""


class TestDocBreadth:
    """The doc breadth tests."""

    @staticmethod
    def unite(*keys):
        """Joins rows that share a value of any key into one family.

        Args:
            *keys: Sequences of one value per row.

        Returns:
            The family of each row, as the smallest row index in it.
        """
        count = len(keys[0])
        owner = list(range(count))

        def root(row):
            while owner[row] != row:
                row = owner[row]
            return row

        for key in keys:
            first = {}
            for row, value in enumerate(key):
                if value is None or (
                    isinstance(value, float) and value != value
                ):
                    continue
                other = first.setdefault(value, row)
                owner[root(row)] = root(other)
        return numpy.array([root(row) for row in range(count)])

    @staticmethod
    def straddles(family, manifest):
        """Families on both sides of the locked split or of any fold.

        Args:
            family: The family of each row.
            manifest: The split's manifest.

        Returns:
            The families found on both sides somewhere.
        """
        found = set(family[list(manifest.training)]) & set(
            family[list(manifest.test)]
        )
        development = numpy.asarray(manifest.training)
        for fit, check in manifest.folds:
            found |= set(family[development[list(fit)]]) & set(
                family[development[list(check)]]
            )
        return found

    @staticmethod
    def tiles(tmp_path):
        """A raster grid with a near-copy and a declared group across blocks.

        Returns:
            The manifest path and the listing sorted as the kind reads it.
        """
        manifest = test_kind_raster.KindRaster.grid(tmp_path)
        listed = pandas.read_csv(manifest)
        source = numpy.load(tmp_path / "tiles" / "00_00.npy")
        numpy.save(tmp_path / "tiles" / "zz_copy.npy", 3.0 * source + 10.0)
        far = listed[listed["path"] == "tiles/20_20.npy"].iloc[0]
        copy = far.copy()
        copy["path"] = "tiles/zz_copy.npy"
        copy["label"] = listed[listed["path"] == "tiles/00_00.npy"][
            "label"
        ].iloc[0]
        listed = pandas.concat([listed, copy.to_frame().T], ignore_index=True)
        listed["site"] = [f"s{index}" for index in range(len(listed))]
        linked = listed["path"].isin(["tiles/00_05.npy", "tiles/15_15.npy"])
        listed.loc[linked, "site"] = "linked"
        listed.to_csv(manifest, index=False)
        return manifest, listed.sort_values("path").reset_index(drop=True)

    def test_copies_groups_and_blocks_stay_on_one_side_of_every_split(
        self, tmp_path
    ):
        """Enforces docs/BREADTH.md:68-68.

        Also enforces website/src/learn/breadth.html:30,
        website/src/pages/docs/modalities.astro:148,
        website/src/pages/docs/modalities.astro:156 and
        website/src/pages/docs/capabilities.astro:23.
        """
        manifest, listed = self.tiles(tmp_path)
        spec = tasks.Config(
            data=tasks.Dataset(
                uri=str(manifest),
                target="label",
                modality="raster",
                group="site",
            ),
            validation=tasks.Validation(strategy="random"),
        )
        frame = raster.RASTER.read(spec)[0]
        split = raster.RASTER.constrain(spec, tasks.Task.BINARY).split(frame)
        # Blocks anchored at the CRS origin, not at the data's corner.
        block = [
            f"{int(west // BLOCK)}:{int(south // BLOCK)}"
            for west, south in zip(
                listed["west"].astype(float),
                listed["south"].astype(float),
                strict=True,
            )
        ]
        original = listed.index[listed["path"] == "tiles/00_00.npy"][0]
        copied = listed.index[listed["path"] == "tiles/zz_copy.npy"][0]
        copies = [None] * len(listed)
        copies[original] = copies[copied] = "copy"
        family = self.unite(block, copies, listed["site"].tolist())
        assert family[original] == family[copied]
        assert not self.straddles(family, split.manifest)
        assert split.manifest.folds
        assert any(
            "replaced by the group split" in n for n in split.manifest.notes
        )

    def test_rows_tied_by_a_cohort_are_purged_from_a_time_ordered_split(self):
        """Enforces docs/BREADTH.md:69-72.

        Also enforces website/src/learn/breadth.html:30 and
        website/src/pages/docs/modalities.astro:148.
        """
        frame, parents = test_media_split_properties.MediaSplitProperties.draw(
            11, 30, 20, 50
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y", time="when"),
            validation=tasks.Validation(strategy="temporal", folds=3),
        )
        split = test_media_split_properties.MediaSplitProperties.divide(
            spec, frame
        )
        assert split.manifest.strategy == "temporal"
        assert any("purged" in note for note in split.manifest.notes)
        assert not self.straddles(numpy.asarray(parents), split.manifest)

    def test_a_missing_group_ties_nothing_and_without_cohorts_the_protocol_holds(
        self,
    ):
        """Enforces docs/BREADTH.md:69-72.

        Also enforces website/src/learn/breadth.html:30.
        """
        frame = test_media_split_properties.MediaSplitProperties.draw(
            7, 40, 0, 40
        )[0]
        frame["group"] = [f"g{index}" for index in range(len(frame))]
        frame.loc[:5, "group"] = None
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y", group="group"),
            validation=tasks.Validation(strategy="random", folds=3),
        )
        split = test_media_split_properties.MediaSplitProperties.divide(
            spec, frame
        )
        # Six rows without a group form no cohort, so none holds two rows and
        # the declared random split applies unchanged.
        assert split.manifest.strategy == "random"
        assert split.manifest.notes[-1].startswith("0 cohorts")
        timed = tasks.Config(
            data=tasks.Dataset(
                uri="<in-memory>", target="y", group="group", time="when"
            ),
            validation=tasks.Validation(
                strategy="temporal", folds=3, entities="unseen"
            ),
        )
        with pytest.raises(errors.BlockedError, match="missing values"):
            test_media_split_properties.MediaSplitProperties.divide(
                timed, frame
            )

    def test_grouped_temporal_orders_whole_groups_by_their_first_timestamp(
        self,
    ):
        """Enforces docs/BREADTH.md:75-78."""
        start = pandas.Timestamp("2024-01-01")
        frames = []
        for index in range(12):
            times = start + pandas.to_timedelta(
                numpy.arange(index * 10, index * 10 + 10), unit="h"
            )
            frames.append(pandas.DataFrame({"g": f"z{11 - index}", "t": times}))
        frame = pandas.concat(frames, ignore_index=True)
        # The first group to start is also the last to end.
        frame.loc[9, "t"] = start + pandas.Timedelta(hours=60)
        frame["x"] = numpy.arange(len(frame), dtype=float)
        frame["y"] = numpy.arange(len(frame), dtype=float) % 3
        frame = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
        settings = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", group="g", time="t"),
            validation=tasks.Validation(folds=3, seed=7),
        )
        succession = temporal.Succession(settings, tasks.Task.REGRESSION)
        order = succession.sequence(
            frame["t"].to_numpy(), frame["g"].to_numpy()
        )
        assert order == [f"z{11 - index}" for index in range(12)]
        part = succession.partition(frame)
        labels = frame["g"].to_numpy()
        assert not set(labels[part.test]) & set(labels[part.development])
        local = labels[part.development]
        for fit, held in part.folds:
            assert not set(local[fit]) & set(local[held])

    @staticmethod
    def field(scale, rows=600, seed=0):
        """Points on a 1000 x 1000 square whose label varies over `scale`."""
        rng = numpy.random.default_rng(seed)
        east = rng.uniform(0, 1000, rows)
        north = rng.uniform(0, 1000, rows)
        label = numpy.sin(east / scale) + numpy.cos(north / scale)
        return pandas.DataFrame(
            {
                "easting": east,
                "northing": north,
                "y": label + rng.normal(scale=0.1, size=rows),
            }
        )

    def test_spatial_blocks_are_square_and_sized_by_the_label(self):
        """Enforces docs/BREADTH.md:75-78."""
        settings = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            validation=tasks.Validation(folds=4, seed=7),
        )
        tiling = spatial.Tiling(settings, tasks.Task.REGRESSION)
        near = self.field(5.0)
        wide = self.field(40.0)
        assert tiling.side(wide) > tiling.side(near)
        side = tiling.side(wide)
        points = wide[["easting", "northing"]].to_numpy()
        places = blocks.Blocks(points=points).label(side)
        for place in set(places):
            inside = points[places == place]
            assert (inside.max(axis=0) - inside.min(axis=0) <= side).all()
        part = tiling.partition(wide)
        assert not set(places[part.test]) & set(places[part.development])

    def test_a_geospatial_block_side_follows_the_labels_spatial_range(self):
        """Enforces website/src/pages/docs/modalities.astro:157.

        Also enforces docs/BREADTH.md:43 and
        website/src/learn/breadth.html:21.
        """
        sides = []
        for scale in (5.0, 40.0):
            frame = self.field(scale).rename(
                columns={"easting": "geo_x", "northing": "geo_y"}
            )
            spec = tasks.Config(
                data=tasks.Dataset(
                    uri="x.geojson", target="y", modality="geospatial"
                )
            )
            splitter = geospatial.GEOSPATIAL.constrain(
                spec, tasks.Task.REGRESSION
            )
            split = splitter.split(frame)
            note = next(
                n for n in split.manifest.notes if "spatial blocks of" in n
            )
            side = float(re.search(r"spatial blocks of (\S+) CRS", note)[1])
            places = blocks.Blocks(
                points=frame[["geo_x", "geo_y"]].to_numpy()
            ).label(side)
            assert not self.straddles(places, split.manifest)
            sides.append(side)
        assert sides[1] > sides[0]

    def test_a_raster_tile_is_read_in_bounded_strips(self, tmp_path):
        """Enforces website/src/pages/docs/modalities.astro:156.

        Also enforces docs/BREADTH.md:43 and
        website/src/learn/breadth.html:21.
        """
        peaks = []
        for pixels in (600, 2_400):
            path = tmp_path / f"{pixels}.npy"
            values = numpy.random.default_rng(1).standard_normal(
                (pixels, pixels, 2)
            )
            numpy.save(path, values.astype("float32"))
            tracemalloc.start()
            try:
                raster.RASTER.trace(path, pandas.Series(dtype=object))
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        # Sixteen times the pixels hold no more memory, beyond one strip.
        assert (
            peaks[1] < peaks[0] + scmle.data.modalities.geospatial.picture.STRIP
        )
        assert peaks[1] < path.stat().st_size / 4

    @pytest.mark.skipif(
        shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
        reason="the optional ffmpeg and ffprobe programs are missing",
    )
    def test_a_video_is_decoded_through_a_pipe_never_whole(self, tmp_path):
        """Enforces docs/BREADTH.md:42.

        Also enforces website/src/learn/breadth.html:20.
        """
        path = test_media_kinds.MediaKinds.clip(
            tmp_path / "long.mp4", "testsrc2", 20.0, "640x480"
        )
        tracemalloc.start()
        try:
            described = video.VIDEO.trace(path, pandas.Series(dtype=object))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert described.features["timing_seconds"] == pytest.approx(20.0)
        assert peak < path.stat().st_size

    def test_an_experimental_kind_without_the_opt_in_is_refused(self, tmp_path):
        """Enforces docs/BREADTH.md:85-86.

        Also enforces website/src/pages/docs/modalities.astro:159.
        """
        manifest = test_kind_audio.KindAudio.collection(tmp_path, count=30)
        declared = project.Project(
            data=str(manifest),
            target="label",
            budget=60,
            modality="audio",
            directory=str(tmp_path / "runs"),
        )
        with pytest.raises(capabilities.UnsupportedError, match="experimental"):
            declared.run()

    def test_geospatial_declares_its_two_further_reasons_on_every_record(self):
        """Enforces docs/BREADTH.md:88-89.

        Also enforces website/src/learn/breadth.html:31 and
        website/src/pages/docs/modalities.astro:159.
        """
        declared = geospatial.GEOSPATIAL.declare()
        assert declared
        for record in declared:
            assert record.status == capabilities.Status.EXPERIMENTAL
            text = " ".join(record.limitations)
            assert "geometry columns, not raw GeoJSON" in text
            assert "resamples rows, not spatial blocks" in text

    def test_the_test_interval_of_a_block_split_resamples_rows(
        self, monkeypatch
    ):
        """Enforces docs/WHAT_SCMLE_CANNOT_DO.md:265-267.

        Also enforces docs/BREADTH.md:88-89,
        website/src/learn/breadth.html:31 and
        website/src/pages/docs/modalities.astro:159.
        """
        frame = self.field(400.0).rename(
            columns={"easting": "geo_x", "northing": "geo_y"}
        )
        spec = tasks.Config(
            data=tasks.Dataset(
                uri="x.geojson", target="y", modality="geospatial"
            )
        )
        split = geospatial.GEOSPATIAL.constrain(
            spec, tasks.Task.REGRESSION
        ).split(frame)
        assert split.manifest.strategy == "group"
        captured = {}

        def run(plan, source):
            captured["input"] = source
            raise errors.CancelledError("the diagnostics input is built")

        monkeypatch.setattr(suite.Suite, "run", run)
        partition = types.SimpleNamespace(
            split=split,
            task=tasks.Task.REGRESSION,
            metric="rmse",
            profile=types.SimpleNamespace(plan=None),
        )
        governor = types.SimpleNamespace(
            until=lambda name: 10.0,
            left=lambda name: 10.0,
            reserve=types.SimpleNamespace(parts={}),
        )
        board = types.SimpleNamespace(
            get=lambda kind: partition,
            find=lambda kind: None,
            services=types.SimpleNamespace(spec=spec, governor=governor),
        )
        stage = types.SimpleNamespace(
            anchor=summary.Summary.anchor, inputs=summary.Summary.inputs
        )
        with pytest.raises(errors.CancelledError):
            summary.Summary.examine(
                stage,
                board,
                None,
                split.test.features,
                split.test.target,
            )
        # No group is declared, so the bootstrap draws rows, not blocks.
        assert captured["input"].groups is None
