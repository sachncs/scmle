"""A file larger than the memory budget runs the whole lifecycle."""

import json

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import pytest
import support

ROWS = 120_000


class TestStreamedRun:
    """The streamed run tests."""

    @pytest.fixture(scope="module")
    def big_file(self, tmp_path_factory):
        path = tmp_path_factory.mktemp("big") / "big.parquet"
        writer = None
        for part in range(4):
            rng = numpy.random.default_rng(part)
            size = ROWS // 4
            x = rng.normal(size=(size, 5))
            y = (x[:, 0] + 0.7 * x[:, 1] + rng.normal(0, 0.5, size) > 0).astype(
                int
            )
            table = pyarrow.table(
                {**{f"x{i}": x[:, i] for i in range(5)}, "y": y}
            )
            writer = writer or pyarrow.parquet.ParquetWriter(path, table.schema)
            writer.write_table(table)
        writer.close()
        return path

    @staticmethod
    def run(tmp_path, path, **kwargs):
        return support.make_project(
            str(path),
            "y",
            budget=300,
            directory=tmp_path,
            memory=0.002,
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def sampled(self, tmp_path_factory, big_file):
        return self.run(tmp_path_factory.mktemp("sampled"), big_file)

    def test_every_locked_row_is_scored_by_streaming_the_file(self, sampled):
        streamed = sampled.evaluation["streamed"]

        assert streamed["of_total"] == ROWS
        assert streamed["rows"] == pytest.approx(0.2 * ROWS, rel=0.05)
        assert streamed["metrics"]["roc_auc"] > 0.9
        in_memory = (
            sampled.evaluation["rows"]["development"]
            + sampled.evaluation["rows"]["test"]
        )
        assert in_memory < ROWS / 3

    def test_the_profile_says_the_file_was_streamed(self, sampled):
        assert any("streamed" in finding for finding in sampled.profile.quality)
        assert sampled.evaluation["validation"] == "preset"

    def test_the_split_side_column_is_never_a_feature(self, sampled):
        assert "split_side" not in sampled.bundle.features

    def test_stream_training_keeps_only_models_that_learn_in_batches(
        self, tmp_path, big_file
    ):
        result = self.run(tmp_path, big_file, training="stream")

        names = {t.model for t in result.trials}
        assert names <= {"dummy", "sgd_logistic"}
        log = json.loads(
            (result.directory / "diagnostics/decision_log.json").read_text()
        )
        reasons = [d["reason"] for d in log["plan"] if d["action"] == "reject"]
        assert any("cannot learn incrementally" in r for r in reasons)
        assert result.evaluation["streamed"]["metrics"]["roc_auc"] > 0.85
        events = [
            json.loads(line)
            for line in (result.directory / "events.jsonl")
            .read_text()
            .splitlines()
        ]
        streamed = [e for e in events if e["kind"] == "training.streamed"]
        assert streamed and streamed[0]["data"]["rows"] > 0.7 * ROWS

    def test_out_of_core_refuses_options_that_need_the_whole_table(
        self, tmp_path, big_file
    ):
        with pytest.raises(ValueError, match="random or stratified"):
            support.make_project(
                str(big_file),
                "y",
                memory=0.002,
                timestamp="x0",
                directory=tmp_path,
            )
        with pytest.raises(ValueError, match=r"data\.memory"):
            support.make_project(
                str(big_file), "y", training="stream", directory=tmp_path
            )

    def test_a_small_file_is_read_normally_even_with_a_budget(self, tmp_path):
        frame = pandas.DataFrame(
            {"a": numpy.random.default_rng(1).normal(size=600)}
        ).assign(y=lambda f: (f.a > 0).astype(int))
        path = tmp_path / "small.parquet"
        frame.to_parquet(path)

        result = support.make_project(
            str(path),
            "y",
            budget=300,
            directory=tmp_path / "runs",
            memory=5.0,
        ).run()

        assert result.evaluation["streamed"] is None
        assert result.evaluation["validation"] != "preset"

    def test_streaming_models_are_not_candidates_for_ordinary_runs(
        self, tmp_path
    ):
        frame = pandas.DataFrame(
            {"a": numpy.random.default_rng(3).normal(size=400)}
        ).assign(y=lambda f: (f.a > 0).astype(int))

        plan = support.make_project(
            frame, "y", budget=300, directory=tmp_path
        ).plan()

        assert "sgd_logistic" not in plan.candidates
        reasons = [
            d.reason for d in plan.decisions if d.technique == "sgd_logistic"
        ]
        assert reasons and "data larger than memory" in reasons[0]
