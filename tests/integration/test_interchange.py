"""Arrow-compatible interchange: Arrow, Polars and Feather in; Arrow out."""

import numpy
import pandas
import pyarrow
import pytest
import support

from scmle.contracts import errors
from scmle.data.readers import interchange
from scmle.data.readers import tabular


class TestInterchange:
    """The interchange tests."""

    @staticmethod
    def run(data, tmp_path, **kwargs):
        return support.make_project(
            data, "y", budget=300, directory=tmp_path, **kwargs
        ).run()

    def test_arrow_table_is_a_first_class_input(self, binary_frame, tmp_path):
        table = pyarrow.Table.from_pandas(binary_frame, preserve_index=False)
        result = self.run(table, tmp_path)
        assert result.evaluation["metrics"]["roc_auc"] > 0.8
        features = binary_frame.drop(columns="y")
        arrow_features = pyarrow.Table.from_pandas(
            features, preserve_index=False
        )
        numpy.testing.assert_array_equal(
            result.bundle.predict(arrow_features),
            result.bundle.predict(features),
        )

    def test_polars_frames_and_lazyframes_are_accepted(
        self, binary_frame, tmp_path
    ):
        polars = pytest.importorskip("polars")
        eager = polars.from_pandas(binary_frame)
        result = self.run(eager, tmp_path / "eager")
        lazy = self.run(eager.lazy(), tmp_path / "lazy")
        assert (
            result.evaluation["digests"]["split"]
            == lazy.evaluation["digests"]["split"]
        )
        features = polars.from_pandas(binary_frame.drop(columns="y"))
        assert len(result.bundle.predict(features)) == len(binary_frame)

    def test_feather_files_are_read_and_scored(self, binary_frame, tmp_path):
        path = tmp_path / "d.feather"
        binary_frame.to_feather(path)
        assert tabular.Loader().load(path).shape == binary_frame.shape
        result = self.run(binary_frame, tmp_path / "r")
        new = tmp_path / "new.arrow"
        binary_frame.drop(columns="y").to_feather(new)
        assert len(result.bundle.predict(new)) == len(binary_frame)

    def test_to_pandas_copies_and_rejects_non_tables(self):
        frame = pandas.DataFrame({"a": [1, 2]})
        copy = interchange.Table(data=frame).frame()
        copy.loc[0, "a"] = 99
        assert frame.loc[0, "a"] == 1
        with pytest.raises(errors.DataError):
            interchange.Table(data=42).frame()
        assert not interchange.Table(data="some/path.csv").tabular()
        assert interchange.Table(data=pyarrow.table({"a": [1]})).tabular()
