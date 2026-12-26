"""Golden behaviour of the CLI commands built on the assurance group."""

import json
import sqlite3

import numpy
import pandas

from scmle import cli
from tests.golden.assurance.worlds import Worlds

MODEL = {
    "c_00": 0.0,
    "c_01": 5.0,
    "c_10": 1.0,
    "c_11": 0.0,
    "t_lo": 0.05,
    "t_hi": 0.5,
    "sources": ["human"] * 4,
    "range_source": "human",
}


class Outputs:
    """Reads what a command printed and wrote."""

    @staticmethod
    def folder(path):
        out = {}
        for item in sorted(path.rglob("*")):
            if item.is_file():
                text = item.read_text(encoding="utf-8")
                try:
                    out[item.name] = json.loads(text)
                except json.JSONDecodeError:
                    out[item.name] = text
        return out

    @staticmethod
    def printed(captured):
        try:
            return json.loads(captured)
        except json.JSONDecodeError:
            return captured


class TestCharter:
    def test_actions(self, golden, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        template = tmp_path / "template.json"
        good = tmp_path / "charter.json"
        good.write_text(
            json.dumps(Worlds.charter().to_dict()), encoding="utf-8"
        )
        key = tmp_path / "key.txt"
        key.write_text("golden-key", encoding="utf-8")
        steps = {}
        for name, argv in (
            ("init", ["charter", "init", str(template)]),
            ("init_again", ["charter", "init", str(template)]),
            ("check_template", ["charter", "check", str(template)]),
            ("check", ["charter", "check", str(good), "--rows", "2000"]),
            (
                "sign",
                [
                    "charter",
                    "sign",
                    str(good),
                    "--key-file",
                    str(key),
                    "--output",
                    str(tmp_path / "signed.json"),
                ],
            ),
            ("sign_unkeyed", ["charter", "sign", str(good)]),
        ):
            code = golden.outcome(cli.main, argv)
            captured = capsys.readouterr()
            steps[name] = {
                "code": code,
                "out": captured.out,
                "err": captured.err,
            }
        golden.check(
            "cli_charter",
            {
                "steps": steps,
                "template": json.loads(template.read_text(encoding="utf-8")),
                "signed": json.loads(
                    (tmp_path / "signed.json").read_text(encoding="utf-8")
                ),
            },
        )


class TestFrame:
    def test_frame(self, golden, tmp_path, capsys):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "customer_id": numpy.arange(200),
                "as_of": pandas.date_range("2024-01-01", periods=200, freq="h"),
                "churn": (rng.random(200) < 0.3).astype(int),
            }
        )
        frame.to_csv(tmp_path / "x.csv", index=False)
        (tmp_path / "request.txt").write_text(
            "Predict churn for each customer.", encoding="utf-8"
        )
        (tmp_path / "source.json").write_text(
            json.dumps(
                {
                    "uri": "warehouse://crm/accounts",
                    "columns": list(frame.columns),
                    "primary_key": ["customer_id"],
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / "cost.json").write_text(json.dumps(MODEL), encoding="utf-8")
        code = golden.outcome(
            cli.main,
            [
                "frame",
                str(tmp_path / "request.txt"),
                "--source",
                str(tmp_path / "source.json"),
                "--data",
                str(tmp_path / "x.csv"),
                "--parse-dates",
                "as_of",
                "--output",
                str(tmp_path / "out"),
                "--cost-model",
                str(tmp_path / "cost.json"),
            ],
        )
        captured = capsys.readouterr()
        golden.check(
            "cli_frame",
            {
                "code": code,
                "out": Outputs.printed(captured.out),
                "err": captured.err,
                "written": Outputs.folder(tmp_path / "out"),
            },
        )


class TestIngest:
    def test_ingest(self, golden, tmp_path, capsys):
        rng = numpy.random.default_rng(1)
        with sqlite3.connect(tmp_path / "world.db") as keeper:
            pandas.DataFrame(
                {
                    "customer_id": numpy.arange(15),
                    "segment": rng.choice(["a", "b"], 15),
                }
            ).to_sql("customers", keeper, index=False)
            pandas.DataFrame(
                {
                    "order_id": numpy.arange(60),
                    "customer_id": rng.integers(0, 15, 60),
                    "amount": rng.integers(5, 200, 60).astype(float),
                }
            ).to_sql("orders", keeper, index=False)
        code = golden.outcome(
            cli.main,
            [
                "ingest",
                "--sqlite",
                str(tmp_path / "world.db"),
                "--tables",
                "customers,orders",
                "--unit",
                "customer",
                "--target-table",
                "customers",
                "--output",
                str(tmp_path / "ingest"),
            ],
        )
        captured = capsys.readouterr()
        written = Outputs.folder(tmp_path / "ingest")
        budget = written.get("ingest_budget.json")
        if isinstance(budget, dict):
            budget.get("spent", {}).pop("seconds", None)
        golden.check(
            "cli_ingest",
            {
                "code": code,
                "out": Outputs.printed(captured.out),
                "written": written,
            },
            masked=("seconds",),
        )
