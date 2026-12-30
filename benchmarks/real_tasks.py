"""The newer task types on real datasets, each against a simple baseline.

Every case loads a real public dataset, runs the full lifecycle, and scores a
simple baseline on exactly the same locked rows (the run's own validation
manifest), so the comparison is like for like. The point is to learn how each
task behaves on messy data (irregular gaps, rare events, confounded
treatment), not to claim wins: cases where the framework does not beat the
baseline are reported as they are.

Usage:
    python -m benchmarks.real_tasks [--only NAME ...] [--budget SECONDS]
        [--output benchmarks/results_real_tasks.json]
"""

import argparse
from collections.abc import Callable
import dataclasses
import json
import logging
import pathlib
import sys
import tempfile
import time
import traceback
from typing import Any

import numpy
import pandas
from sklearn import ensemble
from sklearn import multioutput

import scmle.api.project
import scmle.artifacts.results
from scmle.evaluation import concordance
from scmle.evaluation import multitarget
from scmle.evaluation import ordinal
from scmle.evaluation import ranking
from scmle.evaluation import uplift
from scmle.models.survival import estimators

LOGGER = logging.getLogger(__name__)
RDATASETS = "https://vincentarelbundock.github.io/Rdatasets/csv/"
CACHE = pathlib.Path(tempfile.gettempdir()) / "scmle_real_data"


@dataclasses.dataclass
class Row:
    """One dataset's outcome.

    Attributes:
        dataset: Dataset name.
        task: Task type.
        rows: Rows used.
        metric: Metric name.
        higher_is_better: Orientation of the metric.
        framework: The framework's locked-test score.
        baseline: The baseline's score on the same rows.
        baseline_name: What the baseline is.
        selected: Selected model.
        seconds: Wall-clock time.
        note: What to keep in mind when reading the numbers.
        error: Traceback if the case failed.
    """

    dataset: str
    task: str
    rows: int = 0
    metric: str = ""
    higher_is_better: bool = True
    framework: float = float("nan")
    baseline: float = float("nan")
    baseline_name: str = ""
    selected: str = ""
    seconds: float = 0.0
    note: str = ""
    error: str = ""

    @property
    def verdict(self) -> str:
        """Ahead, behind or level, by the sign of the difference."""
        gap = self.framework - self.baseline
        if not self.higher_is_better:
            gap = -gap
        if numpy.isnan(gap):
            return "n/a"
        return "ahead" if gap > 0 else "behind" if gap < 0 else "level"


def cached(name: str, make: Callable[[], pandas.DataFrame]) -> pandas.DataFrame:
    """Downloads a table once and keeps it as Parquet.

    Args:
        name: Cache file stem under `CACHE`.
        make: Builds the table; called only when the cache file is missing.

    Returns:
        The table read back from the cached Parquet file.
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.parquet"
    if not path.exists():
        make().to_parquet(path)
    return pandas.read_parquet(path)


def rdataset(path: str) -> pandas.DataFrame:
    """A table from the Rdatasets collection.

    Args:
        path: Location of the CSV below the Rdatasets root, for example
            `datasets/nottem.csv`.

    Returns:
        The table, without its `rownames` column if it has one.
    """
    return cached(
        path.replace("/", "_"),
        lambda: pandas.read_csv(RDATASETS + path).drop(
            columns=["rownames"], errors="ignore"
        ),
    )


def openml(name: str, version: int | str = "active") -> pandas.DataFrame:
    """A table from OpenML.

    Args:
        name: OpenML dataset name.
        version: OpenML dataset version, or `"active"` for the active one.

    Returns:
        The dataset's frame, including the target column.
    """
    from sklearn.datasets import fetch_openml

    return cached(
        f"openml_{name}_{version}",
        lambda: fetch_openml(name=name, version=version, as_frame=True).frame,
    )


def split_ids(
    result: scmle.artifacts.results.Run,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Development and locked row positions of a finished run.

    Args:
        result: A finished run whose directory holds its validation manifest.

    Returns:
        The development (train) and locked (test) row positions, as two
        integer arrays.
    """
    manifest = json.loads(
        (result.directory / "validation_manifest.json").read_text()
    )
    return (
        numpy.array(manifest.get("training", manifest.get("train_ids"))),
        numpy.array(manifest.get("test", manifest.get("test_ids"))),
    )


def encode(frame: pandas.DataFrame) -> pandas.DataFrame:
    """Numeric matrix for baselines: dummies, missing filled with medians.

    Args:
        frame: Feature table.

    Returns:
        The frame with categorical columns one-hot encoded as floats and each
        missing value replaced by its column median.
    """
    coded = pandas.get_dummies(frame, dtype=float)
    return coded.fillna(coded.median())


def project(
    frame: pandas.DataFrame, target: Any, root: pathlib.Path, **kw: Any
) -> scmle.api.project.Project:
    """A project with the suite's shared settings.

    Args:
        frame: The dataset.
        target: Target column name, or a list of names for multi-target tasks.
        root: Output directory of the run.
        **kw: Further `Project` arguments; `time_budget` defaults to
            `BUDGET`, `workers` to 2 and `leakage_policy` to `"warn"`.

    Returns:
        The configured, not yet run, project.
    """
    kw.setdefault("budget", BUDGET)
    kw.setdefault("workers", 2)
    kw.setdefault("leakage", "warn")  # public tables, see run_benchmarks
    return scmle.api.project.Project(
        data=frame, target=target, directory=root, **kw
    )


BUDGET = 150
PBC_DEATH_STATUS = 2


def forecast_case(
    name: str,
    frame: pandas.DataFrame,
    value: str,
    clock: str,
    period: int,
    horizon: int,
    root: pathlib.Path,
) -> Row:
    """Forecasts a real series against last-value and seasonal-naive.

    Args:
        name: Display name of the dataset.
        frame: The series as a table.
        value: Name of the value column.
        clock: Name of the time column.
        period: Seasonal period, in steps.
        horizon: Forecast horizon, in steps.
        root: Output directory of the run.

    Returns:
        The row; the baseline is the better (lower mean MAE) of the
        last-value and seasonal-naive forecasts.
    """
    result = project(
        frame,
        value,
        root,
        task="forecast",
        horizon=horizon,
        timestamp=clock,
        period=period,
        folds=3,
    ).run()
    steps = result.evaluation["backtest"]["steps"]
    model = float(numpy.mean([s["model_mae"] for s in steps]))
    naive = {
        "last value": float(numpy.mean([s["last_value_mae"] for s in steps])),
        "seasonal naive": float(
            numpy.mean([s["seasonal_naive_mae"] for s in steps])
        ),
    }
    best = min(naive, key=lambda kind: naive[kind])
    return Row(
        name,
        "forecast",
        len(frame),
        "mean MAE over steps",
        higher_is_better=False,
        framework=model,
        baseline=naive[best],
        baseline_name=best,
        selected=result.model,
        note=f"{horizon} steps ahead, period {period}; baselines "
        + ", ".join(f"{k} {v:.2f}" for k, v in naive.items()),
    )


def survival_case(
    name: str,
    frame: pandas.DataFrame,
    duration: str,
    event: str,
    root: pathlib.Path,
    note: str = "",
) -> Row:
    """Survival against an untuned Cox model on the same rows.

    Args:
        name: Display name of the dataset.
        frame: The dataset.
        duration: Name of the follow-up time column.
        event: Name of the event indicator column.
        root: Output directory of the run.
        note: Text placed at the start of the row's note.

    Returns:
        The row, scored by concordance index on the run's locked rows.
    """
    result = project(frame, duration, root, task="survival", event=event).run()
    train, test = split_ids(result)
    features = frame.drop(columns=[duration, event])
    matrix = encode(features)
    matrix = (matrix - matrix.iloc[train].mean()) / matrix.iloc[
        train
    ].std().replace(0, 1)
    cox = estimators.Hazards().fit(
        matrix.iloc[train].to_numpy(),
        frame[duration].iloc[train].to_numpy(),
        frame[event].iloc[train].to_numpy(),
    )
    base = concordance.Cindex.harrell(
        frame[duration].iloc[test].to_numpy(),
        frame[event].iloc[test].to_numpy(),
        cox.predict(matrix.iloc[test].to_numpy()),
    )
    return Row(
        name,
        "survival",
        len(frame),
        "c_index",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["c_index"],
        baseline=base,
        baseline_name="untuned ridge Cox",
        selected=result.model,
        note=note + f" events {int(frame[event].sum())}/{len(frame)}",
    )


def ordinal_case(
    name: str, frame: pandas.DataFrame, target: str, root: pathlib.Path
) -> Row:
    """Ordered labels against a plain multiclass boosted classifier.

    Args:
        name: Display name of the dataset.
        frame: The dataset.
        target: Name of the ordered label column.
        root: Output directory of the run.

    Returns:
        The row, scored by quadratic weighted kappa on the locked rows.
    """
    order = sorted(frame[target].unique(), key=float)
    result = project(frame, target, root, task="ordinal", order=order).run()
    train, test = split_ids(result)
    ranks = frame[target].map({v: i for i, v in enumerate(order)}).to_numpy()
    features = encode(frame.drop(columns=[target]))
    classifier = ensemble.HistGradientBoostingClassifier(random_state=0).fit(
        features.iloc[train], ranks[train]
    )
    guess = classifier.predict(features.iloc[test])
    base = ordinal.Kappa.measure(ranks[test], guess)
    return Row(
        name,
        "ordinal",
        len(frame),
        "qwk",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["qwk"],
        baseline=base,
        baseline_name="multiclass boosted classifier",
        selected=result.model,
        note=f"{len(order)} ordered levels; MAE in levels "
        f"{result.evaluation['metrics']['mace']:.3f} vs "
        f"{ordinal.Distance.measure(ranks[test], guess):.3f}",
    )


def multilabel_case(
    name: str, frame: pandas.DataFrame, labels: list[str], root: pathlib.Path
) -> Row:
    """Several labels against one boosted classifier per label.

    Args:
        name: Display name of the dataset.
        frame: The dataset.
        labels: Names of the label columns; values are read as true when
            they are 1 or the text `true` in any case.
        root: Output directory of the run.

    Returns:
        The row, scored by the macro-averaged F-score across labels on the
        locked rows.
    """
    frame = frame.copy()
    for label in labels:
        frame[label] = (
            frame[label].astype(str).str.upper().isin(["TRUE", "1"]).astype(int)
        )
    result = project(frame, labels, root, task="multilabel").run()
    train, test = split_ids(result)
    features = frame.drop(columns=labels)
    model = multioutput.MultiOutputClassifier(
        ensemble.HistGradientBoostingClassifier(random_state=0)
    ).fit(features.iloc[train], frame[labels].iloc[train])
    guess = model.predict(features.iloc[test])
    base = multitarget.Macro.measure(frame[labels].iloc[test].to_numpy(), guess)
    return Row(
        name,
        "multilabel",
        len(frame),
        "macro F1",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["f1_macro_labels"],
        baseline=base,
        baseline_name="one boosted classifier per label",
        selected=result.model,
        note=f"{len(labels)} labels; split {result.evaluation['validation']}",
    )


def multioutput_case(
    name: str, frame: pandas.DataFrame, targets: list[str], root: pathlib.Path
) -> Row:
    """Several numbers against one boosted regressor per target.

    Args:
        name: Display name of the dataset.
        frame: The dataset.
        targets: Names of the numeric target columns.
        root: Output directory of the run.

    Returns:
        The row, scored by mean R2 across targets on the locked rows.
    """
    frame = frame.assign(**{t: frame[t].astype(float) for t in targets})
    result = project(frame, targets, root, task="multioutput").run()
    train, test = split_ids(result)
    features = frame.drop(columns=targets)
    model = multioutput.MultiOutputRegressor(
        ensemble.HistGradientBoostingRegressor(random_state=0)
    ).fit(features.iloc[train], frame[targets].iloc[train])
    base = multitarget.Rsquared.measure(
        frame[targets].iloc[test].to_numpy(), model.predict(features.iloc[test])
    )
    return Row(
        name,
        "multioutput",
        len(frame),
        "mean R2",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["r2_mean"],
        baseline=base,
        baseline_name="one boosted regressor per target",
        selected=result.model,
    )


def uplift_case(
    name: str,
    frame: pandas.DataFrame,
    outcome: str,
    treatment: str,
    root: pathlib.Path,
    note: str = "",
) -> Row:
    """Uplift against random ranking, with the randomization verdict.

    Args:
        name: Display name of the dataset.
        frame: The dataset.
        outcome: Name of the outcome column.
        treatment: Name of the treatment indicator column.
        root: Output directory of the run.
        note: Text placed at the start of the row's note.

    Returns:
        The row, scored by the Qini coefficient on the locked rows; the
        baseline is the mean Qini of 50 random rankings.
    """
    result = project(
        frame, outcome, root, task="uplift", treatment=treatment
    ).run()
    test = split_ids(result)[1]
    arm = frame[treatment].to_numpy()[test]
    y = frame[outcome].to_numpy(float)[test]
    generator = numpy.random.default_rng(0)
    chance = float(
        numpy.mean(
            [
                uplift.Trial(
                    outcome=y,
                    treatment=arm,
                    score=generator.normal(size=len(y)),
                ).qini()
                for ignored in range(50)
            ]
        )
    )
    report = result.evaluation["uplift"]
    return Row(
        name,
        "uplift",
        len(frame),
        "qini",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["qini"],
        baseline=chance,
        baseline_name="random ranking (mean of 50)",
        selected=result.model,
        note=note + f" propensity AUC {report['propensity']['auc']:.2f}; "
        f"overall effect {report['average_effect']:+.4f}",
    )


def ranking_case(root: pathlib.Path) -> Row:
    """Web-search ranking against pointwise boosting.

    Args:
        root: Output directory of the run.

    Returns:
        The row, scored by NDCG on the locked queries.
    """
    from huggingface_hub import hf_hub_download

    def load() -> pandas.DataFrame:
        """Reads the first 700 queries of the MSLR-WEB10k validation file.

        The file is downloaded into `CACHE` unless it is already there.

        Returns:
            One row per document with `query`, `relevance` and features `f0`...
        """
        path = hf_hub_download(
            "philipphager/MSLR-WEB10k",
            "validation.parquet",
            repo_type="dataset",
            local_dir=str(CACHE),
        )
        raw = pandas.read_parquet(path).head(700)
        rows = []
        for query, labels, features in zip(
            raw["query"], raw["labels"], raw["features"], strict=True
        ):
            block = pandas.DataFrame(numpy.vstack(features)).add_prefix("f")
            block.insert(0, "relevance", numpy.asarray(labels))
            block.insert(0, "query", query)
            rows.append(block)
        return pandas.concat(rows, ignore_index=True)

    frame = cached("mslr_700", load)
    result = project(
        frame, "relevance", root, task="ranking", query="query"
    ).run()
    train, test = split_ids(result)
    features = frame.drop(columns=["relevance", "query"])
    model = ensemble.HistGradientBoostingRegressor(random_state=0).fit(
        features.iloc[train], frame["relevance"].iloc[train]
    )
    base = ranking.Ndcg.measure(
        ranking.Queries(
            relevance=frame["relevance"].iloc[test].to_numpy(),
            scores=model.predict(features.iloc[test]),
            labels=frame["query"].iloc[test],
        )
    )
    return Row(
        "mslr-web10k (700 queries)",
        "ranking",
        len(frame),
        "ndcg@10",
        higher_is_better=True,
        framework=result.evaluation["metrics"]["ndcg"],
        baseline=base,
        baseline_name="pointwise boosting",
        selected=result.model,
        note=f"{frame['query'].nunique()} queries, 136 features",
    )


def streaming_case(root: pathlib.Path) -> Row:
    """A real 581k-row table streamed under a tiny memory budget.

    Args:
        root: Output directory of the run.

    Returns:
        The row, scored by accuracy on all locked rows; the baseline is
        boosting fitted on every development row.
    """
    from sklearn.datasets import fetch_covtype

    CACHE.mkdir(exist_ok=True)
    path = CACHE / "covertype.parquet"
    if not path.exists():
        data = fetch_covtype(as_frame=True).frame
        data.to_parquet(path)
    result = scmle.api.project.Project(
        data=str(path),
        target="Cover_Type",
        task="classification",
        budget=BUDGET,
        workers=2,
        leakage="warn",
        directory=root,
        memory=0.05,
    ).run()
    streamed = result.evaluation["streamed"]
    # Baseline: boosting trained on every development row, scored on the
    # same hashed locked rows.
    from scmle.data.readers import streaming

    frame = pandas.read_parquet(path)
    side = streaming.Sampler(fraction=0.2, seed=42).allot(
        numpy.arange(len(frame))
    )
    features = frame.drop(columns=["Cover_Type"])
    model = ensemble.HistGradientBoostingClassifier(random_state=0).fit(
        features[side == 0], frame["Cover_Type"][side == 0]
    )
    base = float(
        (
            model.predict(features[side == 1]) == frame["Cover_Type"][side == 1]
        ).mean()
    )
    return Row(
        "covertype (581k rows, 50 MB budget)",
        "streamed",
        len(frame),
        "accuracy on all locked rows",
        higher_is_better=True,
        framework=streamed["metrics"]["accuracy"],
        baseline=base,
        baseline_name="boosting on every development row",
        selected=result.model,
        note=f"{streamed['rows']} locked rows scored by streaming; "
        f"{result.evaluation['rows']['development']} development rows in "
        "memory",
    )


def text_case(root: pathlib.Path) -> Row:
    """SMS spam: sentence embeddings against TF-IDF terms.

    Args:
        root: Output directory of the two runs.

    Returns:
        The row, scored by ROC AUC; the baseline is the same pipeline with
        the TF-IDF text encoder.
    """

    def load() -> pandas.DataFrame:
        """Downloads the SMS spam table.

        Returns:
            The table with its original `sms` and `label` columns.
        """
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "ucirvine/sms_spam",
            "plain_text/train-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(CACHE),
        )
        return pandas.read_parquet(path)

    frame = cached("sms_spam", load).rename(
        columns={"sms": "text", "label": "spam"}
    )
    runs = {}
    for encoding in ("tfidf", "embedding"):
        runs[encoding] = project(
            frame,
            "spam",
            root / encoding,
            task="binary_classification",
            encoding=encoding,
        ).run()
    return Row(
        "sms-spam",
        "text",
        len(frame),
        "roc_auc",
        higher_is_better=True,
        framework=runs["embedding"].evaluation["metrics"]["roc_auc"],
        baseline=runs["tfidf"].evaluation["metrics"]["roc_auc"],
        baseline_name="TF-IDF terms",
        selected=runs["embedding"].model,
        note="same framework run with the text encoder switched",
    )


def build_cases(root: pathlib.Path) -> dict[str, Callable[[], Row]]:
    """Every case by name.

    Args:
        root: Directory under which each case gets its own output folder.

    Returns:
        Mapping of case name to a callable that runs the case and returns
        its row.
    """

    def r(name: str) -> pathlib.Path:
        """The output directory of one case.

        Args:
            name: Case folder name.

        Returns:
            The folder below `root`.
        """
        return root / name

    def air() -> pandas.DataFrame:
        """The AirPassengers series.

        Returns:
            The monthly series from the Rdatasets collection.
        """
        return rdataset("datasets/AirPassengers.csv")

    cases: dict[str, Callable[[], Row]] = {
        "airpassengers": lambda: forecast_case(
            "AirPassengers (monthly, 144)",
            air(),
            "value",
            "time",
            12,
            6,
            r("air"),
        ),
        "nottem": lambda: forecast_case(
            "nottem (monthly temperature, 240)",
            rdataset("datasets/nottem.csv"),
            "value",
            "time",
            12,
            6,
            r("nottem"),
        ),
        "ukgas": lambda: forecast_case(
            "UKgas (quarterly, 108)",
            rdataset("datasets/UKgas.csv"),
            "value",
            "time",
            4,
            4,
            r("ukgas"),
        ),
        "rotterdam": lambda: survival_case(
            "rotterdam breast cancer (2982)",
            rdataset("survival/rotterdam.csv").drop(
                columns=["pid", "dtime", "death"]
            ),
            "rtime",
            "recur",
            r("rotterdam"),
            "recurrence-free time",
        ),
        "pbc": lambda: survival_case(
            "PBC liver (418)",
            rdataset("survival/pbc.csv")
            .drop(columns=["id"])
            .assign(
                status=lambda f: (f.status == PBC_DEATH_STATUS).astype(int)
            ),
            "time",
            "status",
            r("pbc"),
            "death vs censored/transplant",
        ),
        "wine-red": lambda: ordinal_case(
            "wine quality, red (1599)",
            openml("wine-quality-red").rename(columns={"class": "quality"}),
            "quality",
            r("winered"),
        ),
        "wine-white": lambda: ordinal_case(
            "wine quality, white (4898)",
            openml("wine-quality-white").rename(columns={"Class": "quality"}),
            "quality",
            r("winewhite"),
        ),
        "yeast": lambda: multilabel_case(
            "yeast (2417, 14 labels)",
            openml("yeast", 4),
            [f"Class{i}" for i in range(1, 15)],
            r("yeast"),
        ),
        "scene": lambda: multilabel_case(
            "scene (2407, 6 labels)",
            openml("scene"),
            ["Beach", "Sunset", "FallFoliage", "Field", "Mountain", "Urban"],
            r("scene"),
        ),
        "energy": lambda: multioutput_case(
            "energy efficiency (768, 2 loads)",
            openml("energy-efficiency"),
            ["y1", "y2"],
            r("energy"),
        ),
        "nsw": lambda: uplift_case(
            "NSW job training (randomized, 445)",
            rdataset("causaldata/nsw_mixtape.csv")
            .drop(columns=["data_id"])
            .assign(employed=lambda f: (f.re78 > 0).astype(int))
            .drop(columns=["re78"]),
            "employed",
            "treat",
            r("nsw"),
            "randomized experiment.",
        ),
        "lalonde": lambda: uplift_case(
            "Lalonde NSW vs PSID (observational, 614)",
            rdataset("MatchIt/lalonde.csv")
            .assign(employed=lambda f: (f.re78 > 0).astype(int))
            .drop(columns=["re78"]),
            "employed",
            "treat",
            r("lalonde"),
            "NOT randomized: controls come from a survey.",
        ),
        "criteo": lambda: uplift_case(
            "Criteo uplift (randomized, sampled 420k)",
            criteo(),
            "visit",
            "treatment",
            r("criteo"),
            "randomized, 3% sample.",
        ),
        "mslr": lambda: ranking_case(r("mslr")),
        "covertype": lambda: streaming_case(r("covertype")),
        "sms": lambda: text_case(r("sms")),
    }
    return cases


def criteo() -> pandas.DataFrame:
    """A 3% random sample of the Criteo uplift table.

    Returns:
        The sampled table without the `conversion` and `exposure` columns.
    """

    def load() -> pandas.DataFrame:
        """Streams the compressed Criteo file and samples each chunk.

        Returns:
            A 3% random sample (seed 0) of each million-row chunk, without the
            `conversion` and `exposure` columns.
        """
        url = (
            "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/"
            "main/criteo-research-uplift-v2.1.csv.gz"
        )
        parts = [
            chunk.sample(frac=0.03, random_state=0)
            for chunk in pandas.read_csv(url, chunksize=1_000_000)
        ]
        return pandas.concat(parts, ignore_index=True).drop(
            columns=["conversion", "exposure"]
        )

    return cached("criteo_3pct", load)


def format_table(rows: list[Row]) -> str:
    """Markdown table of the results.

    Args:
        rows: The case outcomes.

    Returns:
        The table text; a failed row shows only its name, task and `ERROR`.
    """
    lines = [
        (
            "| dataset | task | rows | metric | framework | baseline | "
            "baseline is | verdict | selected |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        if row.error:
            lines.append(f"| {row.dataset} | {row.task} | | ERROR | | | | | |")
            continue
        lines.append(
            f"| {row.dataset} | {row.task} | {row.rows} | {row.metric} | "
            f"{row.framework:.4f} | {row.baseline:.4f} | {row.baseline_name} | "
            f"{row.verdict} | {row.selected} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Runs the selected real-data cases and writes their rows to a JSON file.

    A case that raises is recorded as a row with its traceback and the run
    continues.

    Args:
        argv: Command-line arguments (`--only` names the cases, `--budget`
            sets the time budget, `--output` the result file); `None` reads
            `sys.argv`.

    Returns:
        Process exit status: 0 when no case failed, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument(
        "--output", default="benchmarks/results_real_tasks.json"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING, format="%(message)s", stream=sys.stdout
    )
    LOGGER.setLevel(logging.INFO)
    global BUDGET  # noqa: PLW0603 -- a module setting the command line sets once, before any case runs
    BUDGET = args.budget
    rows: list[Row] = []
    with tempfile.TemporaryDirectory() as scratch:
        cases = build_cases(pathlib.Path(scratch))
        for name, case in cases.items():
            if args.only and name not in args.only:
                continue
            LOGGER.info("running %s ...", name)
            started = time.monotonic()
            try:
                row = case()
            except Exception:  # noqa: BLE001 -- report every case, even when one fails
                row = Row(name, "?", error=traceback.format_exc(limit=5))
                LOGGER.error("%s failed:\n%s", name, row.error)  # noqa: TRY400 -- row.error already holds the limited traceback
            row.seconds = time.monotonic() - started
            rows.append(row)
            LOGGER.info("%s", format_table([row]).splitlines()[-1])
    LOGGER.info("\n%s", format_table(rows))
    pathlib.Path(args.output).write_text(
        json.dumps(
            {"results": [dataclasses.asdict(r) for r in rows]}, indent=2
        ),
        encoding="utf-8",
    )
    return 0 if all(not r.error for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
