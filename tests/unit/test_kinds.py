"""The data Kind: one protocol, the tabular kind as its first implementation."""

import numpy
import pandas
import pytest

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data.readers import tabular
from scmle.data.splitting import splitters
from scmle.evaluation import metrics
from scmle.evaluation import selection
import scmle.models.registry
from scmle.pipeline import engine
from scmle.pipeline import kinds
from scmle.pipeline import pricing
from scmle.pipeline import products
from scmle.pipeline import profiler
from scmle.pipeline import roster
import scmle.pipeline.services
from scmle.pipeline.stages import ingestion
from scmle.runtime import limits


class TestKinds:
    """The kinds tests."""

    @staticmethod
    def rows(count=60):
        generator = numpy.random.default_rng(0)
        return pandas.DataFrame(
            {
                "a": generator.normal(size=count),
                "b": generator.choice(["x", "y", "z"], size=count),
                "y": numpy.arange(count) % 2,
            }
        )

    @staticmethod
    def config(uri="x.csv", **data):
        return tasks.Config(data=tasks.Dataset(uri=uri, target="y", **data))

    def test_the_tabular_kind_is_a_kind_and_is_registered(self):
        kind = kinds.KINDS.pick(self.config().data)
        assert isinstance(kind, kinds.Tabular)
        assert isinstance(kind, kinds.Kind)
        assert kind.name == "tabular"
        assert set(kinds.KINDS) == {
            "tabular",
            "document",
            "graph",
            "image",
            "video",
            "audio",
            "raster",
            "geospatial",
            "text",
        }

    def test_every_registered_kind_is_a_kind_named_as_registered(self):
        for name, kind in kinds.KINDS.items():
            assert isinstance(kind, kinds.Kind)
            assert kind.name == name

    def test_the_roster_enrols_exactly_what_every_kind_declares(self):
        declared = {
            record.key
            for kind in kinds.KINDS.values()
            for record in kind.declare()
        }
        assert {
            record.key for record in roster.Roster().enrol().catalogue()
        } == declared

    def test_an_unregistered_file_modality_is_refused_with_its_details(
        self,
        monkeypatch,
    ):
        # `text` has a kind; with it unregistered it stands for any file-backed
        # modality without one.
        registered = {k: v for k, v in kinds.KINDS.items() if k != "text"}
        monkeypatch.setattr(kinds, "KINDS", kinds.Roster(registered))
        data = self.config("notes.txt", modality="text").data
        with pytest.raises(
            capabilities.UnsupportedError,
            match="file-backed modality has no registered ingestion adapter",
        ) as failure:
            kinds.KINDS.pick(data)
        assert failure.value.details == {
            "status": "unsupported",
            "reason": "file-backed modality has no ingestion adapter",
            "modality": "text",
            "uri": "notes.txt",
            "supported_modalities": sorted(registered),
        }

    def test_the_reader_reads_a_whole_file_without_a_stream(self, tmp_path):
        path = tmp_path / "data.csv"
        self.rows().to_csv(path, index=False)
        spec = self.config(str(path))
        frame, stream = kinds.Tabular().read(spec)
        assert stream is None
        pandas.testing.assert_frame_equal(
            frame, tabular.Loader().load(str(path))
        )

    def test_the_reader_streams_a_file_over_the_memory_budget(self, tmp_path):
        path = tmp_path / "data.csv"
        self.rows(400).to_csv(path, index=False)
        spec = self.config(str(path), memory=1e-9)
        assert kinds.Tabular().overflows(spec.data)
        frame, stream = kinds.Tabular().read(spec)
        assert stream is not None
        assert stream[1].rows == 400
        assert "split_side" in frame.columns

    def test_the_findings_are_the_profilers_portrait(self):
        spec = self.config()
        frame = self.rows()
        manifest = tabular.Snapshot(frame=frame, uri="x.csv").manifest(
            "y", "tabular"
        )
        found = kinds.Tabular().survey(
            spec, frame, manifest, tasks.Task.BINARY, 0.5
        )
        expected = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY, 0.5
        )
        assert isinstance(found, scmle.contracts.data.Portrait)
        assert found.plan == expected.plan
        assert found.quality == expected.quality

    def test_the_split_constraints_are_the_splitter_of_the_spec(self):
        spec = self.config(group="g")
        splitter = kinds.Tabular().constrain(spec, tasks.Task.BINARY)
        assert isinstance(splitter, splitters.Splitter)
        assert (
            splitter.strategy
            == splitters.Splitter(spec, tasks.Task.BINARY).scheme()
        )

    def test_the_featuriser_drops_every_column_outside_the_plan(self):
        plan = scmle.contracts.data.Blueprint(
            numeric=("a",), categorical=("b",)
        )
        featuriser = kinds.Tabular().featurise(
            plan, scmle.contracts.data.Preprocessing()
        )
        values = featuriser.fit_transform(self.rows())
        assert values.shape[0] == 60
        assert "y" not in set(featuriser.get_feature_names_out())

    def test_the_decoder_keeps_ordinal_labels_and_defers_otherwise(self):
        assert kinds.Tabular().decode(("low", "high")) == ("low", "high")
        assert kinds.Tabular().decode(None) is None

    def test_the_featurise_cost_is_the_profilers_bound(self):
        kind = kinds.Tabular()
        assert kind.cost(1000, 10, 2, 600.0) == pricing.Price.estimate(
            1000, 10, 2, 600.0
        )
        with pytest.raises(errors.InputError):
            kind.cost(-1, 10, 2, 600.0)

    @staticmethod
    def provide(spec):
        return scmle.pipeline.services.Services(
            spec=spec,
            registry=scmle.models.registry.Catalog.stock(),
            catalog=metrics.CATALOG,
            policy=selection.Averager(spec.selection),
            governor=limits.Governor(spec.resources, 100.0),
            frame=TestKinds.rows(),
        )

    def test_a_board_holds_each_applied_product_by_type(self):
        board = engine.Board.start(self.provide(self.config()))
        with pytest.raises(errors.OrderError, match="Intake"):
            board.get(ingestion.Intake)
        assert board.find(ingestion.Intake) is None
        made = ingestion.Ingest().execute(board)
        assert board.get(ingestion.Intake) is made
        assert board.find(ingestion.Intake) is made
        assert made.kind is kinds.TABULAR

    def test_a_product_applied_to_a_board_without_products_is_refused(self):
        class Board:
            pass

        target = Board()
        made = ingestion.Intake(
            frame=self.rows(),
            manifest=tabular.Snapshot(frame=self.rows(), uri="x.csv").manifest(
                "y", "tabular"
            ),
            notes=[],
            read=0.0,
            stream=None,
        )
        with pytest.raises(AttributeError):
            made.apply(target)
        assert vars(target) == {}
        assert isinstance(made, products.Derived)
