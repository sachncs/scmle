"""Tests for the command-line interface."""

import hashlib
import io
import json
import logging

import pandas

from scmle import cli
from scmle.cli import delivery
from scmle.cli import intake
from scmle.data.catalog import Catalog


class TestCli:
    """The cli tests."""

    def test_plan_run_predict_roundtrip(self, binary_frame, tmp_path, caplog):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:21.
        # Enforces docs/BEGINNER_FINDINGS.md:37.
        # Enforces website/src/learn/beginner-findings.html:22.
        # Enforces website/src/learn/when-things-go-wrong.html:10.
        caplog.set_level(logging.INFO)
        data = tmp_path / "d.csv"
        binary_frame.to_csv(data, index=False)
        common = [
            str(data),
            "--target",
            "y",
            "--output-dir",
            str(tmp_path / "runs"),
        ]
        assert cli.Registry.main(["plan", *common, "--budget", "120"]) == 0
        assert "Candidates:" in caplog.text
        caplog.clear()
        assert not (tmp_path / "runs").exists()

        assert cli.Registry.main(["run", *common, "--budget", "120"]) == 0
        assert "selected" in caplog.text and "artifacts:" in caplog.text
        caplog.clear()
        bundle_dir = next((tmp_path / "runs").glob("run_*")) / "model"

        features = binary_frame.drop(columns="y")
        features.to_csv(tmp_path / "new.csv", index=False)
        output = tmp_path / "pred.csv"
        code = cli.Registry.main(
            [
                "predict",
                "--trusted",
                str(bundle_dir),
                str(tmp_path / "new.csv"),
                "--output",
                str(output),
            ]
        )
        refused = cli.Registry.main(
            [
                "predict",
                str(bundle_dir),
                str(tmp_path / "new.csv"),
                "--output",
                str(output),
            ]
        )
        assert refused == cli.EXIT_FAILED
        assert "unauthenticated" in caplog.text
        predictions = pandas.read_csv(output)
        assert code == 0 and len(predictions) == len(binary_frame)
        assert {"prediction", "proba_0", "proba_1"} <= set(predictions.columns)

    def test_blocked_run_returns_exit_code_two(
        self, binary_frame, tmp_path, caplog
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:22.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:83.
        # Enforces website/src/learn/when-things-go-wrong.html:11.
        # Enforces website/src/learn/when-things-go-wrong.html:50.
        broken = binary_frame.assign(y=range(len(binary_frame)))
        broken["y"] = broken["y"] % 5
        path = tmp_path / "d.csv"
        broken.to_csv(path, index=False)
        code = cli.Registry.main(
            [
                "run",
                str(path),
                "--target",
                "y",
                "--output-dir",
                str(tmp_path / "r"),
            ]
        )
        assert code == cli.EXIT_BLOCKED
        assert "blocked:" in caplog.text

    def test_missing_file_returns_failure_code(self, tmp_path, caplog):
        code = cli.Registry.main(
            ["plan", str(tmp_path / "nope.csv"), "--target", "y"]
        )
        assert code == cli.EXIT_FAILED
        assert "data error" in caplog.text

    def test_commands_are_polymorphic(self):
        names = [command.name for command in cli.Registry.commands()]
        assert names == [
            "plan",
            "run",
            "resume",
            "estimate",
            "backtest",
            "catalog",
            "predict",
            "batch",
            "serve",
            "export-onnx",
            "package",
            "ingest",
            "charter",
            "claims",
            "frame",
            "loop",
            "operate",
            "deploy",
            "trail",
            "cluster",
            "forget",
            "retire",
            "delete",
        ]
        assert all(isinstance(c, cli.Command) for c in cli.Registry.commands())

    def test_catalog_command_catalogs_tabular_data_and_writes_verified_artifact(
        self, tmp_path, capsys
    ):
        """The command emits the public catalog contract and persists it."""
        data = tmp_path / "events.csv"
        pandas.DataFrame(
            {"value": [1, 2, 2], "label": ["keep", "drop", "drop"]}
        ).to_csv(data, index=False)
        output = tmp_path / "catalog.json"

        code = cli.Registry.main(
            [
                "catalog",
                str(data),
                "--label-column",
                "label",
                "--source-uri",
                "s3://bucket/events.csv?version=7",
                "--output",
                str(output),
            ]
        )

        assert code == cli.EXIT_OK
        emitted = json.loads(capsys.readouterr().out)
        restored = Catalog.read(output)
        assert emitted == restored.encode()
        assert restored.shape == (3, 2)
        assert restored.source.uri == "s3://bucket/events.csv?version=7"
        assert restored.label.field == "label"
        assert restored.label.status == "observed"

    def test_catalog_command_does_not_infer_a_label_column(
        self, tmp_path, capsys
    ):
        """A table without an explicit label stays unsupervised evidence."""
        data = tmp_path / "events.csv"
        pandas.DataFrame({"value": [1, 2], "label": ["keep", "drop"]}).to_csv(
            data, index=False
        )

        assert cli.Registry.main(["catalog", str(data)]) == cli.EXIT_OK

        emitted = json.loads(capsys.readouterr().out)
        assert emitted["label"]["status"] == "not_declared"
        assert emitted["label"]["field"] is None

    def test_catalog_command_catalogs_raw_bytes_without_decoding(
        self, tmp_path, capsys
    ):
        """An explicit raw-byte input remains opaque and receives direct identity."""
        payload = b"not a tabular format"
        raw_path = tmp_path / "payload.unknown"
        raw_path.write_bytes(payload)

        assert (
            cli.Registry.main(["catalog", "--raw-bytes", str(raw_path)])
            == cli.EXIT_OK
        )

        emitted = json.loads(capsys.readouterr().out)
        assert emitted["kind"] == "bytes"
        assert emitted["digests"]["content"] == (
            f"sha256:{hashlib.sha256(payload).hexdigest()}"
        )
        assert (
            "modality_specific_decoding_was_not_attempted"
            in emitted["limitations"]
        )

    def test_catalog_command_reads_raw_bytes_from_standard_input(
        self, monkeypatch, capsys
    ):
        """The '-' input gives a pipe-friendly raw-byte catalog path."""
        payload = b"streamed bytes"
        monkeypatch.setattr(
            intake.sys,
            "stdin",
            io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8"),
        )

        assert cli.Registry.main(["catalog", "-"]) == cli.EXIT_OK

        emitted = json.loads(capsys.readouterr().out)
        assert emitted["source"]["uri"] == "memory://stdin"
        assert emitted["samples"] == 1

    def test_catalog_command_rejects_unknown_tabular_suffix(
        self, tmp_path, caplog
    ):
        """Unknown formats fail through the existing data-error exit convention."""
        path = tmp_path / "events.unknown"
        path.write_bytes(b"opaque")

        assert cli.Registry.main(["catalog", str(path)]) == cli.EXIT_FAILED
        assert "data error" in caplog.text

    def test_predict_with_explicit_renames(
        self, binary_frame, tmp_path, monkeypatch
    ):
        data = tmp_path / "d.csv"
        binary_frame.to_csv(data, index=False)
        code = cli.Registry.main(
            [
                "run",
                str(data),
                "--target",
                "y",
                "--output-dir",
                str(tmp_path / "runs"),
                "--leaders",
                "0",
            ]
        )
        assert code == 0
        bundle_dir = next((tmp_path / "runs").glob("run_*")) / "model"
        renamed = binary_frame.drop(columns="y").rename(
            columns={"a": "A_value", "b": "B"}
        )
        renamed.to_csv(tmp_path / "new.csv", index=False)
        output = tmp_path / "pred.csv"
        base = [
            "predict",
            "--trusted",
            str(bundle_dir),
            str(tmp_path / "new.csv"),
            "--output",
            str(output),
        ]
        assert (
            cli.Registry.main(base) == cli.EXIT_FAILED
        )  # exact names required by default
        writes = []
        real_write = delivery.durability.disk.write

        def record_write(path, content):
            writes.append((path, content))
            return real_write(path, content)

        monkeypatch.setattr(delivery.durability.disk, "write", record_write)
        code = cli.Registry.main(
            [*base, "--rename", "A_value=a", "--case-insensitive"]
        )
        assert code == 0 and len(pandas.read_csv(output)) == len(binary_frame)
        assert writes and writes[0][0] == output

    def test_config_file_and_flags_reach_the_full_specification(
        self, binary_frame, tmp_path
    ):
        import json

        data = tmp_path / "d.csv"
        binary_frame.to_csv(data, index=False)
        config = tmp_path / "config.json"
        config.write_text(
            json.dumps(
                {
                    "selection": {"tiebreaker": "lower_variance"},
                    "ensemble": {"size": 0},
                    "strategies": {"leaders": 0},
                    "search": {"leaders": 0},
                }
            )
        )
        args = [
            "run",
            str(data),
            "--target",
            "y",
            "--output-dir",
            str(tmp_path / "runs"),
            "--budget",
            "300",
            "--config",
            str(config),
            "--folds",
            "3",
            "--enforcement",
            "cooperative",
            "--leakage",
            "block",
        ]
        assert cli.Registry.main(args) == 0
        saved = json.loads(
            next((tmp_path / "runs").glob("run_*"))
            .joinpath("config.json")
            .read_text()
        )
        assert saved["selection"]["tiebreaker"] == "lower_variance"
        assert saved["validation"]["folds"] == 3
        assert saved["resources"]["enforcement"] == "cooperative"
        assert saved["leakage"] == "block"
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"mystery": {}}))
        assert cli.Registry.main([*args[:-8], "--config", str(bad)]) != 0
