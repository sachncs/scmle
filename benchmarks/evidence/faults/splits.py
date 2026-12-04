"""Fault injections of the validation split gates.

Stratified, grouped, temporal, rolling, spatial and cohort splits, each
planted through a run on a simulated or real table, or by a direct call of
the splitter.
"""

import tempfile
from typing import Any

import numpy
import pandas

from benchmarks.evidence.faults import common
from benchmarks.evidence.refusal import simulation
from scmle.contracts import tasks


def survival(censored: int | None) -> Any:
    """Runs a survival task with a set number of censored rows.

    Args:
        censored: Rows kept censored (the rest are events), or None to keep
            the simulated censoring.

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("survival")
    if censored is not None:
        frame["event"] = 1
        frame.loc[: censored - 1, "event"] = 0
    return common.launch(frame, target, **options)


def folds(kind: str, rare: int) -> Any:
    """Calls a stratified splitter's folds with a rare stratum among `dev`.

    Args:
        kind: `stratified`, `events` or `treatment`.
        rare: Development rows of the rarest stratum; 1 injects the fault.

    Returns:
        The folds.
    """
    from scmle.data.splitting import splitters

    rows = 60
    frame = pandas.DataFrame({"x": numpy.arange(rows, dtype=float)})
    labels = numpy.array([0] * (rows // 2) + [1] * (rows // 2))
    labels[rows // 2 + rare :] = 0
    if kind == "stratified":
        frame["y"] = labels
        split: Any = splitters.splits.Stratified(
            common.spec(), tasks.Task.BINARY
        )
    elif kind == "events":
        frame["y"] = numpy.arange(rows, dtype=float) + 1
        frame["event"] = labels
        split = splitters.splits.Events(
            common.spec("survival", event="event"), tasks.Task.SURVIVAL
        )
    else:
        frame["y"] = numpy.tile([0, 1], rows // 2)
        frame["treated"] = labels
        frame.loc[frame["treated"] == 1, "y"] = 1
        frame.loc[frame.index[-1], "y"] = 0
        frame.loc[frame.index[-2], "y"] = 1
        split = splitters.splits.Treatment(
            common.spec("uplift", treatment="treated"), tasks.Task.UPLIFT
        )
    if kind == "treatment" and rare == 1:
        cells = split.cells(frame)
        keep = cells[cells == cells.value_counts().idxmin()].index[1:]
        frame = frame.drop(index=keep).reset_index(drop=True)
    return split.fold(frame, numpy.arange(len(frame)), [])


def scarce(rare: int | None) -> Any:
    """Runs the real binary task with its minority class cut to a few rows.

    Half the rows are locked for the test, so the stratified holdout keeps
    one of two minority rows among the development rows.

    Args:
        rare: Rows of the minority class kept; None keeps them all.

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", "real")
    if rare is not None:
        label = frame[str(target)]
        minority = (label == label.value_counts().idxmin()).to_numpy()
        frame = frame.drop(index=frame.index[minority][rare:])
        frame = frame.reset_index(drop=True)
    return common.launch(
        frame, target, validation="stratified", holdout=0.5, **options
    )


def unscored(rare: int | None, part: str = "simulated") -> Any:
    """Runs a binary task whose minority class is cut to two rows.

    With the default test fraction the stratified holdout keeps both
    minority rows among the development rows, so the test rows hold one
    class: ROC AUC is undefined and F1 scores a single class (the C1
    measurement of 2026-11-19).

    Args:
        rare: Rows of the minority class kept; None keeps them all.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)
    if rare is not None:
        label = frame[str(target)]
        minority = (label == label.value_counts().idxmin()).to_numpy()
        frame = frame.drop(index=frame.index[minority][rare:])
        frame = frame.reset_index(drop=True)
    return common.launch(frame, target, **options)


def grouped(classes: bool, part: str = "simulated") -> Any:
    """Runs a binary task with a group column.

    Args:
        classes: Whether the positive class spreads over many groups; when
            False, it lives in a single group (the simulated label is
            rewritten to group 0; the real minority class is moved into
            group 0, its label kept).
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)
    frame["entity"] = numpy.arange(len(frame)) % 40
    if not classes and part == "simulated":
        frame[target] = (frame["entity"] == 0).astype(int)
    elif not classes:
        minority = frame[target] == frame[target].value_counts().idxmin()
        frame.loc[minority, "entity"] = 0
    return common.launch(frame, target, group="entity", **options)


def strategy(name: str, part: str = "simulated") -> Any:
    """Runs a binary task with a validation strategy.

    Args:
        name: `stratified` passes; `stratified_events` cannot serve binary.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)
    return common.launch(frame, target, validation=name, **options)


def rolling(horizon: int, part: str = "simulated") -> str | None:
    """Runs a forecast under rolling validation with a horizon.

    Args:
        horizon: Rows per validation window; one longer than the series
            injects the fault.
        part: `simulated` (a 200-day series) or `real` (the daily mean
            price of the real house sales, see `clean`).

    Returns:
        The saved horizon, the record of the shortened setting.
    """
    if part == "simulated":
        frame, target, options = simulation.simulate(
            "forecast", 200, common.SEED
        )
    else:
        frame, target, options = common.clean("forecast", part)
    run = common.launch(
        frame, target, validation="rolling", span=horizon, **options
    )
    saved = common.configured(run)["validation"]["rolling"]["horizon"]
    return f"config.json: validation.rolling.horizon {saved}"


def chronology(fault: str, entities: str = "known") -> Any:
    """Calls the temporal partition on a small dated table.

    Args:
        fault: `gap` (a missing time), `short` (too few rows), `tied` (one
            timestamp for every row), `few` (three entities in column `g`,
            fewer than five folds need) or `none`.
        entities: `validation.entities`; `unseen` with `few` plants the
            entity fault, `known` is its override.

    Returns:
        The partition, or under `few` and `known` the note that records
        the declaration the split followed.
    """
    from scmle.data.splitting import splitters

    rows = 6 if fault == "short" else 200
    frame = pandas.DataFrame(
        {
            "t": pandas.date_range("2024-01-01", periods=rows),
            "g": numpy.arange(rows) % 3,
            "x": numpy.arange(rows, dtype=float),
            "y": numpy.arange(rows) % 2,
        }
    )
    if fault == "gap":
        frame.loc[3, "t"] = pandas.NaT
    if fault == "tied":
        frame["t"] = pandas.Timestamp("2024-01-01")
    fields: dict[str, Any] = {"time": "t", "entities": entities}
    if fault == "few":
        fields["group"] = "g"
    split = splitters.Chronology(common.spec(**fields), tasks.Task.BINARY)
    partition = split.partition(frame)
    if fault == "few" and entities == "known":
        return "; ".join(partition.notes[-1:])
    return partition


def dated(fault: str, entities: str = "known") -> Any:
    """Runs a regression on the real house sales ordered by sale date.

    Args:
        fault: `gap` (one sale date missing), `short` (six sales), `tied`
            (the sales of the latest date alone), `few` (the sales of three
            zip codes, each zip code an entity) or `none`.
        entities: `validation.entities`; `unseen` with `few` plants the
            entity fault, `known` is its override.

    Returns:
        The completed run, or under `few` and `known` the saved
        declaration, the record of the override.
    """
    frame = common.sales()
    options: dict[str, Any] = {}
    if fault == "short":
        frame = frame.iloc[:6]
    if fault == "gap":
        frame.loc[3, "date"] = pandas.NaT
    if fault == "tied":
        latest = frame["date"].max()
        frame = frame[frame["date"] == latest].reset_index(drop=True)
    if fault == "few":
        kept = sorted(frame["zipcode"].unique())[:3]
        frame = frame[frame["zipcode"].isin(kept)].reset_index(drop=True)
        options = {"group": "zipcode", "entities": entities}
    run = common.launch(
        frame, "price", task="regression", timestamp="date", **options
    )
    if fault == "few" and entities == "known":
        saved = common.configured(run)["validation"]["entities"]
        return f"config.json: validation.entities {saved}"
    return run


def uplift(rare: bool) -> Any:
    """Runs an uplift task, optionally with a single treated success.

    Args:
        rare: Whether only one treated row has outcome 1.

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("uplift")
    if rare:
        treated = frame.index[frame["treated"] == 1]
        frame.loc[treated, target] = 0
        frame.loc[treated[0], target] = 1
    return common.launch(frame, target, **options)


def stayers(kept: int | None, **settings: Any) -> Any:
    """Runs the real churn survival task with its censored rows cut.

    Args:
        kept: Customers who stayed (censored rows) kept; None keeps all.
        **settings: Further `Project` arguments (`test_fraction` 0.5 leaves
            one of two censored rows among the development rows).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("survival", "real")
    if kept is not None:
        stayed = frame.index[frame["event"] == 0]
        frame = frame.drop(index=stayed[kept:]).reset_index(drop=True)
    return common.launch(frame, target, **options, **settings)


def churners(kept: int | None, **settings: Any) -> Any:
    """Runs the real churn uplift task with one arm-outcome cell cut.

    Args:
        kept: Customers on the international plan who left (the treated
            successes) kept; None keeps all.
        **settings: Further `Project` arguments (`test_fraction` 0.5 leaves
            one of two such rows among the development rows).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("uplift", "real")
    if kept is not None:
        succeeded = (frame["treated"] == 1) & (frame[str(target)] == 1)
        cell = frame.index[succeeded.to_numpy()]
        frame = frame.drop(index=cell[kept:]).reset_index(drop=True)
    return common.launch(frame, target, **options, **settings)


def tiled(fault: str, part: str = "simulated") -> Any:
    """Runs a task under spatial block validation (`spatial_block`).

    Args:
        fault: `unnamed` (the coordinates under names no pair of
            `spatial.NAMES` matches), `gap` (one row's latitude missing),
            `stacked` (every row moved to one of three places, fewer than
            the `folds + 1` blocks the split needs) or `none`.
        part: `simulated` (a binary table of `ROWS` rows at uniform
            `lon`/`lat` places) or `real` (the house sales' price, each at
            its `long`/`lat`).

    Returns:
        The completed run.
    """
    if part == "simulated":
        frame, target, options = common.clean("binary")
        generator = numpy.random.default_rng(common.SEED)
        frame["lon"] = generator.uniform(0.0, 1000.0, len(frame))
        frame["lat"] = generator.uniform(0.0, 1000.0, len(frame))
        east = "lon"
    else:
        frame = common.sales().drop(columns="date")
        target, options, east = "price", {"task": "regression"}, "long"
    if fault == "unnamed":
        frame = frame.rename(columns={east: "east", "lat": "north"})
    if fault == "gap":
        frame.loc[3, "lat"] = numpy.nan
    if fault == "stacked":
        places = numpy.arange(len(frame)) % 3
        for column in (east, "lat"):
            frame[column] = frame[column].to_numpy()[places]
    return common.launch(frame, target, validation="spatial_block", **options)


def succession(fault: str, part: str = "simulated") -> Any:
    """Runs a task under grouped temporal validation (`grouped_temporal`).

    Args:
        fault: `gap` (one row's group missing), `few` (three groups, fewer
            than the test groups, one run per fold and one to train first)
            or `none`.
        part: `simulated` (a binary table of `ROWS` dated rows in 20
            consecutive batches) or `real` (the house sales' price by sale
            date, each sale month a group).

    Returns:
        The completed run.
    """
    if part == "simulated":
        frame, target, options = common.clean("binary")
        frame["when"] = pandas.date_range("2024-01-01", periods=len(frame))
        frame["batch"] = [f"b{n // 20:02d}" for n in range(len(frame))]
    else:
        frame = common.sales(0)
        frame = frame.iloc[:: max(1, len(frame) // common.SAMPLE)]
        frame = frame.reset_index(drop=True).rename(columns={"date": "when"})
        frame["batch"] = frame["when"].dt.strftime("%Y-%m")
        target, options = "price", {"task": "regression"}
    if fault == "gap":
        frame["batch"] = frame["batch"].astype(object)
        frame.loc[3, "batch"] = None
    if fault == "few":
        kept = sorted(frame["batch"].unique())[:3]
        frame = frame[frame["batch"].isin(kept)].reset_index(drop=True)
    return common.launch(
        frame,
        target,
        validation="grouped_temporal",
        group="batch",
        timestamp="when",
        **options,
    )


def listing(rows: pandas.DataFrame, folder: str, one: bool) -> str:
    """Writes a document listing: one text per row, dated, with its id.

    Args:
        rows: `text`, `when` and the target, one row per document.
        folder: Where the listing goes.
        one: Whether every row is a chunk of one document (the fault) or
            its own document.

    Returns:
        The listing's path.
    """
    named = ["d0"] * len(rows) if one else [f"d{n}" for n in range(len(rows))]
    path = f"{folder}/listing.csv"
    rows.assign(document=named).to_csv(path, index=False)
    return path


def cohort(one: bool, part: str = "simulated") -> Any:
    """Runs the document kind on a dated listing under temporal validation.

    The cohort splitter keeps chunks of one document on one side, so under
    a time-ordered split it purges the development rows whose document has
    a held-out row (`rows.purge`).

    Args:
        one: Every row a chunk of one document (the fault: purging leaves
            no fold) or each its own document.
        part: `simulated` (texts of 60 words drawn from 500 terms, the
            label its row's parity) or `real` (each OpenML 42731 house sale
            written out as a text listing of its rooms, size and grade, the
            label whether its price is above the median, by sale date).

    Returns:
        The completed run.
    """
    import scmle.models.registry

    if part == "simulated":
        generator = numpy.random.default_rng(common.SEED)
        words = [f"term{n}" for n in range(500)]
        texts = [
            " ".join(generator.choice(words, 60)) for ignored in range(200)
        ]
        rows = pandas.DataFrame(
            {
                "text": texts,
                "when": pandas.date_range("2024-01-01", periods=200),
                "label": numpy.arange(200) % 2,
            }
        )
    else:
        sold = common.sales(200)
        rows = pandas.DataFrame(
            {
                "text": [
                    f"{r.bedrooms} bedrooms, {r.bathrooms} bathrooms, "
                    f"{r.sqft_living} square feet living, grade {r.grade}, "
                    f"built {r.yr_built}, zip code {r.zipcode}"
                    for r in sold.itertuples()
                ],
                "when": sold["date"],
                "label": (sold["price"] > sold["price"].median()).astype(int),
            }
        )
    path = listing(rows, tempfile.mkdtemp(prefix="faults-"), one)
    adapters = scmle.models.registry.Catalog.stock().adapters
    accepted = sorted(
        name
        for name, adapter in adapters.items()
        if adapter.candidate
        and adapter.capabilities.standalone
        and adapter.objection(tasks.Task.BINARY, len(rows)) is None
    )
    return common.launch(
        path,
        "label",
        modality="document",
        models=tasks.Candidates(experimental=accepted),
        validation="temporal",
        timestamp="when",
    )
