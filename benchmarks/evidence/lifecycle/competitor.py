"""AutoGluon and FLAML, run out of process in their own pinned environments.

c15.md, Arms: AutoGluon (`autogluon.tabular==1.6.4` with its LightGBM,
CatBoost and XGBoost extras, preset `medium_quality`) and FLAML
(`flaml[automl]==2.8.0`, default estimator list) each run in their own
Python 3.13 environment and never enter the project environment. Each
environment is pinned by a lock file beside this module (`LOCKS`:
`autogluon.txt` and `flaml.txt`, every package at an exact version with
its hashes, resolved by `uv pip compile --universal --python-version 3.13
--generate-hashes`), and the runner hashes both files into the harness
digest (`runner.Runner.digest`). `Command` builds the line that runs this
module's worker with `uv run --isolated --no-project --python 3.13
--with-requirements <lock>`, so uv installs exactly the locked packages
into a throwaway environment and the project's own environment and lock
file are never touched. The worker imports the tool lazily and reads and
writes plain CSV and JSON, so it needs nothing but the tool and its own
dependencies (pandas and numpy are in both locks).

    python -m benchmarks.evidence.lifecycle.competitor --tool flaml \
        --input DIR --output FILE --budget 60 --seed 7 --kind binary

The worker fits on `train.csv` (the rows outside the holdout, target
column `target`, class codes for classification) within `--budget`
seconds and writes, for the rows of `test.csv`, the class probabilities
(one column per code in `classes`) or the predicted values, the tool's
leaderboard by family (higher is better) and its feature importances where
the tool exposes them cheaply. This module imports neither scmle nor
scikit-learn at load time, so the isolated environment needs neither.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

logger = logging.getLogger(__name__)

MODULE = "benchmarks.evidence.lifecycle.competitor"
# c15.md, Arms: the pinned competitor versions, AutoGluon's preset and the
# interpreter both locks were resolved for. FLAML runs its default
# estimator list. They live here, not in `settings`, so the worker loads
# without the project environment.
AUTOGLUON = "autogluon.tabular[lightgbm,catboost,xgboost]==1.6.4"
FLAML = "flaml[automl]==2.8.0"
PRESET = "medium_quality"
INTERPRETER = "3.13"
TOOLS = ("autogluon", "flaml")
PINS = {"autogluon": AUTOGLUON, "flaml": FLAML}
# The lock file of each tool's environment, resolved from its pin.
HERE = Path(__file__).resolve().parent
LOCKS = {tool: HERE / f"{tool}.txt" for tool in TOOLS}
TARGET = "target"
# The harness families each tool's own model names belong to.
GLUON = {
    "boosting": ("GBM", "CAT", "XGB"),
    "linear": ("LR",),
    "forest": ("RF", "XT"),
}
PREFIXES = {
    "LightGBM": "boosting",
    "CatBoost": "boosting",
    "XGBoost": "boosting",
    "LinearModel": "linear",
    "RandomForest": "forest",
    "ExtraTrees": "forest",
}
ESTIMATORS = {
    "boosting": ["lgbm", "xgboost", "catboost"],
    "linear": ["lrl1"],
    "forest": ["rf", "extra_tree"],
}
FLAMES = {
    "lgbm": "boosting",
    "xgboost": "boosting",
    "xgb_limitdepth": "boosting",
    "catboost": "boosting",
    "lrl1": "linear",
    "lrl2": "linear",
    "rf": "forest",
    "extra_tree": "forest",
}


class Command:
    """The command line that runs one competitor round in isolation."""

    def build(
        self,
        tool: str,
        inputs: Path,
        output: Path,
        budget: int,
        seed: int,
        kind: str,
        family: str | None,
        cpus: int,
    ) -> list[str]:
        """The `uv run --isolated` line for one round.

        Args:
            tool: `autogluon` or `flaml`.
            inputs: Folder holding `train.csv` and `test.csv`.
            output: The JSON file the worker writes.
            budget: Seconds the tool may fit for (`run_budget`).
            seed: The round's seed.
            kind: `binary`, `multiclass` or `regression`.
            family: The family the analyst chose, or None for the tool's
                default search.
            cpus: CPU threads the tool may use, the scmle arms' count.

        Returns:
            The argument list for `subprocess.run`.

        Raises:
            ValueError: For an unknown tool.
        """
        if tool not in TOOLS:
            raise ValueError(f"tool must be one of {TOOLS}")
        line = ["uv", "run", "--isolated", "--no-project"]
        line += ["--python", INTERPRETER]
        line += ["--with-requirements", str(LOCKS[tool])]
        line += ["python", "-m", MODULE]
        line += [
            "--tool",
            tool,
            "--input",
            str(inputs),
            "--output",
            str(output),
        ]
        line += ["--budget", str(budget), "--seed", str(seed), "--kind", kind]
        line += ["--cpus", str(cpus)]
        if family is not None:
            line += ["--family", family]
        if tool == "autogluon":
            line += ["--preset", PRESET]
        return line


class Worker:
    """Fits one tool inside its isolated environment."""

    def parser(self) -> argparse.ArgumentParser:
        """The worker's arguments."""
        found = argparse.ArgumentParser(description=__doc__)
        found.add_argument("--tool", choices=TOOLS, required=True)
        found.add_argument("--input", type=Path, required=True)
        found.add_argument("--output", type=Path, required=True)
        found.add_argument("--budget", type=int, required=True)
        found.add_argument("--seed", type=int, required=True)
        found.add_argument("--kind", required=True)
        found.add_argument("--family", default=None)
        found.add_argument("--cpus", type=int, required=True)
        found.add_argument("--preset", default=PRESET)
        return found

    def main(self, arguments: list[str] | None = None) -> int:
        """Reads the inputs, fits the tool and writes its predictions."""
        options = self.parser().parse_args(arguments)
        import pandas

        train = pandas.read_csv(options.input / "train.csv")
        test = pandas.read_csv(options.input / "test.csv")
        start = time.perf_counter()
        if options.tool == "autogluon":
            found = self.gluon(options, train, test)
        else:
            found = self.flaml(options, train, test)
        found["seconds"] = time.perf_counter() - start
        options.output.write_text(json.dumps(found), encoding="utf-8")
        return 0

    def gluon(
        self, options: argparse.Namespace, train: Any, test: Any
    ) -> dict[str, Any]:
        """AutoGluon at its preset, restricted to a family once chosen."""
        from autogluon.tabular import TabularPredictor

        extra: dict[str, Any] = {}
        if options.family is not None:
            extra["hyperparameters"] = {
                key: {} for key in GLUON[options.family]
            }
        predictor = TabularPredictor(
            label=TARGET,
            problem_type=options.kind,
            path=str(options.output.parent / "autogluon"),
            verbosity=0,
        ).fit(
            train,
            time_limit=options.budget,
            presets=options.preset,
            ag_args_fit={"random_seed": options.seed},
            num_cpus=options.cpus,
            **extra,
        )
        board: dict[str, float] = {}
        for row in predictor.leaderboard(silent=True).itertuples():
            family = next(
                (
                    f
                    for p, f in PREFIXES.items()
                    if str(row.model).startswith(p)
                ),
                None,
            )
            if family is not None:
                board[family] = max(
                    board.get(family, -1e300), float(row.score_val)
                )
        return self.write(predictor, options.kind, test, board, {})

    def flaml(
        self, options: argparse.Namespace, train: Any, test: Any
    ) -> dict[str, Any]:
        """FLAML's AutoML, its default estimators until a family is chosen."""
        from flaml import AutoML

        automl = AutoML()
        extra: dict[str, Any] = {}
        if options.family is not None:
            extra["estimator_list"] = ESTIMATORS[options.family]
        task = (
            "regression" if options.kind == "regression" else "classification"
        )
        features = train.drop(columns=[TARGET])
        automl.fit(
            features,
            train[TARGET],
            task=task,
            time_budget=options.budget,
            seed=options.seed,
            n_jobs=options.cpus,
            verbose=0,
            **extra,
        )
        board: dict[str, float] = {}
        for name, loss in (automl.best_loss_per_estimator or {}).items():
            family = FLAMES.get(name)
            if family is not None and loss is not None:
                board[family] = max(board.get(family, -1e300), -float(loss))
        importance = {}
        values = getattr(automl, "feature_importances_", None)
        if values is not None:
            names = list(getattr(automl, "feature_names_in_", features.columns))
            importance = {
                str(n): float(v) for n, v in zip(names, values, strict=False)
            }
        return self.write(automl, options.kind, test, board, importance)

    def write(
        self,
        model: Any,
        kind: str,
        test: Any,
        board: dict[str, float],
        importance: dict[str, float],
    ) -> dict[str, Any]:
        """The worker's reply: predictions on `test`, board, importances."""
        rows = test.drop(columns=[TARGET], errors="ignore")
        if kind == "regression":
            return {
                "classes": [],
                "predictions": [float(v) for v in model.predict(rows)],
                "board": board,
                "importance": importance,
            }
        probabilities = model.predict_proba(rows)
        classes = [
            int(c)
            for c in getattr(
                probabilities, "columns", getattr(model, "classes_", [])
            )
        ]
        return {
            "classes": classes,
            "predictions": [
                [float(v) for v in r]
                for r in getattr(probabilities, "values", probabilities)
            ],
            "board": board,
            "importance": importance,
        }


if __name__ == "__main__":
    sys.exit(Worker().main())
