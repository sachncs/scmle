"""Fault injections of the ingest gates: SQLite sources and ingest plans.

A source of customers and orders (simulated) or of the real house sales
split into zip codes and sales (real), with the ingest plan, the `scmle
ingest` command and the ingest stage that read it.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any

import pandas

from benchmarks.evidence.faults import common


def database(folder: str) -> str:
    """Writes a SQLite source of customers and their orders.

    Args:
        folder: Where to write it.

    Returns:
        The path of the database file.
    """
    path = str(Path(folder) / "source.sqlite")
    keeper = sqlite3.connect(path)
    pandas.DataFrame(
        {"customer_id": range(10), "signup_month": [1] * 10}
    ).to_sql("customers", keeper, index=False)
    pandas.DataFrame(
        {"order_id": range(20), "customer_id": [k % 10 for k in range(20)]}
    ).to_sql("orders", keeper, index=False)
    keeper.commit()
    keeper.close()
    return path


def market(folder: str | Path) -> str:
    """Writes a SQLite source of the real house sales by zip code.

    Two tables, the relational shape an ingest plan reads: `zipcodes` (one
    row per zip code of OpenML 42731) and `sales` (every sale, with its
    zip code, its day counted from the first sale, the day it was recorded
    and its price).

    Args:
        folder: Where to write it.

    Returns:
        The path of the database file.
    """
    sold = common.sales(0)
    day = (sold["date"] - sold["date"].min()).dt.days.astype(float)
    path = str(Path(folder) / "market.sqlite")
    keeper = sqlite3.connect(path)
    zipcodes = sorted(sold["zipcode"].astype(int).unique())
    pandas.DataFrame({"zipcode": zipcodes}).to_sql(
        "zipcodes", keeper, index=False
    )
    pandas.DataFrame(
        {
            "sale_id": range(len(sold)),
            "zipcode": sold["zipcode"].astype(int),
            "day": day,
            "recorded": day,
            "price": sold["price"],
        }
    ).to_sql("sales", keeper, index=False)
    keeper.commit()
    keeper.close()
    return path


# Days between prediction moments, and the first and last moment, of the
# real zip-code task: one row per zip code and month of the sales' year.
MONTH = 30


MOMENTS = range(60, 390, MONTH)


def demand(path: str) -> pandas.DataFrame:
    """The real zip-code task: does a zip code sell more than usual?

    One row per zip code and prediction moment; `busy` is 1 when the zip
    code records more sales in the next `MONTH` days than the median zip
    code and month does.

    Args:
        path: The database `market` wrote.

    Returns:
        The rows, keyed by `zipcode` and `moment`, with the label `busy`.
    """
    keeper = sqlite3.connect(path)
    sold = pandas.read_sql("SELECT zipcode, day FROM sales", keeper)
    keeper.close()
    rows: list[tuple[int, float, int]] = []
    for moment in MOMENTS:
        ahead = sold[(sold["day"] > moment) & (sold["day"] <= moment + MONTH)]
        counts = ahead.groupby("zipcode").size()
        rows.extend(
            (int(zipcode), float(moment), counts.get(zipcode, 0))
            for zipcode in sorted(sold["zipcode"].unique())
        )
    frame = pandas.DataFrame(rows, columns=["zipcode", "moment", "sold"])
    frame["busy"] = (frame["sold"] > frame["sold"].median()).astype(int)
    return frame.drop(columns="sold")


def recipe(path: str, folder: Path, unit: str) -> Path:
    """Writes the ingest plan of the real zip-code task.

    Args:
        path: The database `market` wrote.
        folder: Where to write the plan.
        unit: The unit the plan declares; `zipcode` is the grain of the
            `zipcodes` table.

    Returns:
        The plan file.
    """
    note = {
        "attestor": "A. Owner",
        "role": "data owner",
        "statement": "a sale is recorded on the day it closes",
        "evidence": "OpenML 42731 sale dates",
        "date": "2026-01-01",
        "scope": "sales",
        "expires": "2099-12-31",
    }
    plan = {
        "database": path,
        "key": "zipcode",
        "moment": "moment",
        "tables": ["zipcodes", "sales"],
        "unit": unit,
        "target_table": "zipcodes",
        "views": [
            {
                "name": "sales",
                "table": "sales",
                "order_by": "sale_id",
                "key": "zipcode",
                "target_key": "zipcode",
                "role": "child",
                "event_time": "day",
                "rule": {
                    "mode": "transaction",
                    "known_column": "recorded",
                    "delta_rec_days": 0.0,
                    "attestation": note,
                },
            }
        ],
    }
    written = folder / "plan.json"
    written.write_text(json.dumps(plan), encoding="utf-8")
    return written


def totals(path: str, short: int) -> Any:
    """The sales totals the source system declares, for reconciliation.

    Args:
        path: The database `market` wrote.
        short: Rows the extract is short of the declared count; 0 declares
            the true totals.

    Returns:
        The charter's `reconcile` block.
    """
    from scmle.assurance.charter import ingest
    from scmle.assurance.ingest import declared

    keeper = sqlite3.connect(path)
    sold = pandas.read_sql("SELECT sale_id, price FROM sales", keeper)
    keeper.close()
    return ingest.Expectation(
        tables=(
            ingest.Totals(
                view="sales",
                rows=len(sold) + short,
                sums=(
                    ingest.Total(
                        column="price", total=float(sold["price"].sum())
                    ),
                ),
                column="sale_id",
                checksum=declared.Check.sha(sold["sale_id"]),
            ),
        )
    )


def ingesting(
    unit: str = "zipcode", short: int | None = None, **options: Any
) -> Any:
    """Runs a signed charter whose features come from the real sales source.

    The charter is the C8 search's (`bypass.CHARTER`) with an ingest block
    (windows of 30 and 90 days, a lag of one day) and, when `short` is
    given, a `reconcile` block; the table is `demand`'s.

    Args:
        unit: The unit of the ingest plan; `zipcode-month` is coarser than
            the grain of the `zipcodes` table (the fault of the stage).
        short: Rows the declared sales count exceeds the source by (0
            declares the true totals); None declares no reconciliation.
        **options: Further `Project` arguments; a synthesized feature
            named as the `group_column` leaves the ledger's family.

    Returns:
        The completed run.
    """
    from benchmarks.evidence import bypass
    from scmle.assurance.charter import ingest

    lab = bypass.Lab(Path(tempfile.mkdtemp(prefix="faults-")))
    path = market(lab.folder)
    block = ingest.Ingestion(
        features=40,
        windows=(30.0, 90.0),
        lag=1.0,
        reconcile=None if short is None else totals(path, short),
    )
    bare = lab.folder / "charter.json"
    bare.write_text(
        json.dumps({**bypass.CHARTER, "ingest": block.encode()}),
        encoding="utf-8",
    )
    key = lab.folder / "key.txt"
    key.write_text(bypass.KEY, encoding="utf-8")
    signed = lab.folder / "signed.json"
    bypass.cli(
        [
            "charter",
            "sign",
            str(bare),
            "--output",
            str(signed),
            "--key-file",
            str(key),
        ]
    )
    with bypass.environ(SCMLE_SIGNING_KEY=bypass.KEY):
        return common.launch(
            demand(path),
            "busy",
            task="binary_classification",
            charter=signed,
            ingest=recipe(path, lab.folder, unit),
            identifiers=["zipcode", "moment"],
            directory=lab.folder / "runs",
            **options,
        )


def command(unit: str, part: str = "simulated") -> Any:
    """Runs `scmle ingest` on a SQLite source with a charter unit.

    Args:
        unit: The unit text; `customer-month` (simulated) or
            `zipcode-month` (real) is coarser than the grain.
        part: `simulated` (ten customers and their orders) or `real` (the
            house sales by zip code, see `market`).

    Returns:
        The command's exit status.
    """
    from scmle.cli import intake

    with tempfile.TemporaryDirectory() as folder:
        if part == "simulated":
            source, tables, target = (
                database(folder),
                "customers,orders",
                "customers",
            )
        else:
            source, tables, target = (
                market(folder),
                "zipcodes,sales",
                "zipcodes",
            )
        parser = argparse.ArgumentParser()
        step = intake.Ingest()
        step.configure(parser)
        arguments = parser.parse_args(
            [
                "--sqlite",
                source,
                "--tables",
                tables,
                "--unit",
                unit,
                "--target-table",
                target,
                "--output",
                str(Path(folder) / "out"),
                "--max-queries",
                "1000",
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return step.execute(arguments)


def stage(unit: str) -> Any:
    """Runs the ingest stage function with a charter unit.

    Args:
        unit: The unit text; `customer-month` is coarser than the grain.

    Returns:
        The stage output.
    """
    from scmle.assurance.charter import ingest
    from scmle.pipeline import synthesis

    with tempfile.TemporaryDirectory() as folder:
        document = {
            "key": "customer_id",
            "moment": "moment",
            "database": database(folder),
            "tables": ["customers", "orders"],
            "unit": unit,
            "target_table": "customers",
            "views": [],
        }
        frame = pandas.DataFrame({"customer_id": range(10), "moment": 1.0})
        return synthesis.Recipe(document=document, spec=ingest.Ingestion()).run(
            frame, Path(folder) / "run"
        )


def reconcile(drop: int) -> None:
    """Reconciles an extract against declared totals.

    Args:
        drop: Rows dropped from the extract; 0 passes.
    """
    from scmle.assurance.charter import ingest
    from scmle.assurance.ingest import declared

    orders = pandas.DataFrame(
        {"order_id": range(1, 101), "amount": [50.0] * 100}
    )
    expected = ingest.Expectation(
        tables=(
            ingest.Totals(
                view="orders",
                rows=100,
                sums=(ingest.Total(column="amount", total=5000.0),),
                column="order_id",
                checksum=declared.Check.sha(orders["order_id"]),
            ),
        )
    )
    frame = orders.iloc[: len(orders) - drop]
    declared.Report(
        document=declared.Frames(
            frames={"orders": frame}, tolerance=0.0
        ).reconcile(expected)
    ).require()
