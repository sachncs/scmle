"""Commands that read a data file: plan, run, resume and backtest."""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import logging
import pathlib
from typing import Any
from typing import cast

from scmle.api import estimation
from scmle.api import project
from scmle.cli import command
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.evaluation import forecasting
from scmle.evaluation import parameter_estimation
from scmle.optimization import optimizers
from scmle.pipeline import kinds
from scmle.runtime import config

logger = logging.getLogger(__name__)


class Options:
    """The project options of a command that builds a `Project`.

    Attributes:
        parser: The argument parser of the command.
    """

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        """Holds the parser the options are added to.

        Args:
            parser: The argument parser of the command.
        """
        self.parser = parser

    def constrain(self) -> None:
        """Adds the monotonic, fairness, timing and strategy options."""
        self.parser.add_argument(
            "--monotonic",
            nargs="*",
            default=[],
            metavar="COLUMN=SIGN",
            help="predictions must not fall (+1) or rise (-1) as COLUMN grows",
        )
        self.parser.add_argument(
            "--sensitive",
            nargs="*",
            default=[],
            help="columns whose groups the fairness audit compares",
        )
        self.parser.add_argument(
            "--privileged",
            nargs="*",
            default=[],
            metavar="COLUMN=VALUE",
            help="a value of a sensitive column's privileged group "
            "(repeat for more values; default: its majority group)",
        )
        self.parser.add_argument(
            "--mitigation",
            default=None,
            metavar="NAME",
            help="the AIF360 mitigation to apply, by class name "
            "(for example Reweighing)",
        )
        self.parser.add_argument(
            "--extended",
            nargs="*",
            default=[],
            metavar="GROUP=SECONDS",
            help="opt into a costly assurance group with its time budget",
        )
        self.parser.add_argument(
            "--optout",
            nargs="*",
            default=[],
            metavar="GATE=REASON",
            help="opt out of a release gate, giving the recorded reason",
        )
        self.parser.add_argument(
            "--delay",
            nargs="*",
            default=[],
            metavar="COLUMN=ROWS",
            help="columns known only ROWS rows after the row they describe",
        )
        self.parser.add_argument(
            "--embargo",
            type=int,
            default=0,
            help="rows dropped between training and validation windows",
        )
        self.parser.add_argument(
            "--unavailable",
            nargs="*",
            default=[],
            help="columns known only after the outcome (excluded)",
        )
        self.parser.add_argument(
            "--strategies",
            nargs="*",
            help="data strategies to evaluate (default: all standard ones)",
        )
        self.parser.add_argument(
            "--enforcement", choices=["hard", "cooperative"], default="hard"
        )

    def govern(self) -> None:
        """Adds the model exclusion, leakage, charter and config options."""
        self.parser.add_argument(
            "--exclude-models",
            nargs="*",
            default=[],
            help="model names to skip",
        )
        self.parser.add_argument(
            "--exclude-families",
            nargs="*",
            default=[],
            help="model families to skip (for example deep_learning)",
        )
        self.parser.add_argument(
            "--leakage",
            choices=["warn", "block"],
            default="warn",
        )
        self.parser.add_argument(
            "--charter",
            help="analysis charter (see `scmle charter init`): splits off a "
            "sealed confirmation set the exploration stages cannot read",
        )
        self.parser.add_argument(
            "--attestations",
            help="JSON file of per-column attestations that a strong "
            "predictor flagged by the leakage screen is legitimate "
            "(charter runs only)",
        )
        self.parser.add_argument(
            "--config",
            help="JSON file with the nested sections `search`, `strategies`, "
            "`ensemble`, `derivation`, `selection` and `decision` "
            "(same fields as the specification classes)",
        )
        self.parser.add_argument(
            "--estimation",
            help="JSON file declaring a parameter estimate (`estimand` and "
            "`policy`), made beside model selection and kept in the run",
        )

    def roles(self) -> None:
        """Adds the options naming the columns that play a role in the data."""
        self.parser.add_argument("--group")
        self.parser.add_argument("--weight")
        self.parser.add_argument("--event")
        self.parser.add_argument("--query")
        self.parser.add_argument("--treatment")
        self.parser.add_argument("--baseline")
        self.parser.add_argument(
            "--comparator",
            choices=("frozen_rule", "selected_model"),
            default="frozen_rule",
        )
        self.parser.add_argument("--draft")
        self.parser.add_argument("--propensity")
        self.parser.add_argument("--action")
        self.parser.add_argument("--ingest")
        self.parser.add_argument("--time")
        self.parser.add_argument("--temporal", action="store_true")
        self.parser.add_argument("--identifiers", nargs="*", default=[])


class Builder(command.Command):
    """Shared arguments for commands that build an `Project`."""

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds data and project options.

        Args:
            parser: The argument parser of this command.
        """
        options = Options(parser)
        parser.add_argument(
            "data",
            help="CSV or Parquet file, or the source of the declared "
            "modality (a manifest, a directory of label folders, a graph "
            "directory or a vector file)",
        )
        parser.add_argument("--target", required=True, nargs="+")
        parser.add_argument(
            "--modality",
            choices=sorted(kinds.KINDS),
            default="tabular",
            help="the kind of data the source holds; every kind but "
            "tabular is experimental and needs `models.experimental` "
            "in the --config file",
        )
        parser.add_argument("--task", default="auto")
        parser.add_argument("--metric")
        parser.add_argument(
            "--budget",
            type=int,
            default=1800,
            help="time budget in seconds",
        )
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument(
            "--memory",
            type=float,
            help="largest in-memory size of the data in GB",
        )
        parser.add_argument(
            "--training", choices=["sample", "stream"], default="sample"
        )
        parser.add_argument("--horizon", type=int)
        parser.add_argument("--period", type=int)
        parser.add_argument("--order", nargs="+")
        parser.add_argument(
            "--unlabeled",
            choices=["block", "ignore", "pseudo_label"],
            default="block",
        )
        options.roles()
        parser.add_argument("--exclude", nargs="*", default=[])
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument(
            "--leaders",
            type=int,
            default=2,
            help="models to hyperparameter-tune (0 disables search)",
        )
        parser.add_argument(
            "--configurations",
            type=int,
            default=6,
        )
        parser.add_argument(
            "--optimizer",
            choices=sorted(optimizers.Optimizer.registry),
            default="random",
        )
        parser.add_argument("--output-dir", default="runs")
        self.validators(parser)
        options.constrain()
        options.govern()

    @staticmethod
    def parse(pairs: list[str]) -> dict[str, int]:
        """Reads `COLUMN=NUMBER` pairs given on the command line.

        Args:
            pairs: The pairs, each split at its first `=`.

        Returns:
            Each column mapped to its integer.
        """
        return {
            pair.split("=", 1)[0]: int(pair.split("=", 1)[1]) for pair in pairs
        }

    @classmethod
    def declarations(cls, args: argparse.Namespace) -> Mapping[str, Any]:
        """Reads the fairness and assurance flags and the `--estimation` file.

        Args:
            args: The parsed command-line arguments.

        Returns:
            `fairness` and `assurance` sections built from their flags, and
            `estimand` and `policy` when a declaration file is given.

        Raises:
            InputError: If a `COLUMN=VALUE`, `GROUP=SECONDS` or
                `GATE=REASON` item has no `=`.
        """
        privileged: dict[str, list[str | int | float | bool]] = {}
        for column, value in cls.pairs(args.privileged, "--privileged"):
            privileged.setdefault(column, []).append(value)
        found: dict[str, Any] = {
            "fairness": tasks.Fairness(
                sensitive=args.sensitive,
                privileged=privileged,
                mitigation=args.mitigation,
            ),
            "assurance": tasks.Assurance.model_validate(
                {
                    "extended": dict(cls.pairs(args.extended, "--extended")),
                    "optout": dict(cls.pairs(args.optout, "--optout")),
                }
            ),
        }
        if args.estimation is None:
            return found
        declared = estimation.Declaration.load(args.estimation)
        return {
            **found,
            "estimand": declared.estimand,
            "policy": declared.policy,
        }

    @staticmethod
    def pairs(items: Sequence[str], flag: str) -> list[tuple[str, str]]:
        """Splits `NAME=VALUE` command-line items at their first `=`.

        Args:
            items: The items given to the flag.
            flag: The flag, named in the refusal.

        Returns:
            One (name, value) pair per item, in order.

        Raises:
            InputError: If an item has no `=`.
        """
        loose = [item for item in items if "=" not in item]
        if loose:
            logger.debug("refused %s items without '='", flag)
            raise errors.InputError(f"{flag} takes NAME=VALUE items")
        return [
            (item.partition("=")[0], item.partition("=")[2]) for item in items
        ]

    def scaffold(self, args: argparse.Namespace) -> project.Project:
        """Creates the project described by the arguments.

        Args:
            args: The parsed command-line arguments, including the optional
                `--config` sections file.

        Returns:
            The project; search, model and strategy settings given on the
            command line are used unless the config file sets that section.
        """
        return project.Project(
            data=args.data,
            target=args.target[0] if len(args.target) == 1 else args.target,
            modality=args.modality,
            task=args.task,
            metric=args.metric,
            budget=args.budget,
            workers=args.workers,
            identifiers=args.identifiers,
            group=args.group,
            weight=args.weight,
            event=args.event,
            query=args.query,
            treatment=args.treatment,
            memory=args.memory,
            training=args.training,
            horizon=args.horizon,
            period=args.period,
            order=args.order,
            unlabeled=args.unlabeled,
            timestamp=args.time,
            temporal=args.temporal,
            excluded=args.exclude,
            seed=args.seed,
            validation=args.validation,
            folds=args.folds,
            holdout=args.test,
            rows=args.embargo,
            constraints=self.parse(args.monotonic),
            span=args.rolling_horizon,
            window=args.rolling_window,
            delays=self.parse(args.delay),
            unavailable=args.unavailable,
            enforcement=args.enforcement,
            leakage=args.leakage,
            charter=args.charter,
            attestations=args.attestations,
            baseline=args.baseline,
            subject=args.comparator,
            draft=args.draft,
            propensity=args.propensity,
            action=args.action,
            ingest=args.ingest,
            directory=args.output_dir,
            **self.sections(args),
        )

    def sections(self, args: argparse.Namespace) -> Mapping[str, Any]:
        """The project's config sections, from the file and the flags.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The sections of the `--config` file and the declarations, with
            the search, model and strategy settings of the command line
            added where the file does not set that section.
        """
        sections = {
            **self.declarations(args),
            **config.Overlay.read(args.config).sections,
        }
        sections.setdefault(
            "search",
            tasks.Search(
                leaders=args.leaders,
                configurations=args.configurations,
                optimizer=args.optimizer,
            ),
        )
        if args.exclude_models or args.exclude_families:
            sections.setdefault(
                "models",
                tasks.Candidates(
                    models=args.exclude_models,
                    families=args.exclude_families,
                ),
            )
        if args.strategies is not None:
            sections.setdefault(
                "strategies", tasks.Strategies(names=args.strategies)
            )
        return sections


class Plan(Builder):
    """Prints the proposed plan without training."""

    name = "plan"
    help = "analyze the data and print the proposed plan"

    def execute(self, args: argparse.Namespace) -> int:
        """Logs the summary of the execution plan at INFO level.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        logger.info("%s", self.scaffold(args).plan().summary())
        return command.EXIT_OK


class Run(Builder):
    """Trains, selects, tests and packages."""

    name = "run"
    help = "execute the full workflow"

    def execute(self, args: argparse.Namespace) -> int:
        """Runs the project and logs the result summary and run directory.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        result = self.scaffold(args).run()
        logger.info("%s", result.summary())
        if result.estimation is not None:
            result.estimation.announce()
        logger.info("artifacts: %s", result.directory)
        return command.EXIT_OK


class Estimation(command.Command):
    """Estimates a declared parameter without training a model."""

    name = "estimate"
    help = "estimate a declared parameter with its interval, or say why not"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the data, declaration and output options.

        Args:
            parser: The argument parser of this command.
        """
        parser.add_argument("data", help="CSV or Parquet file")
        parser.add_argument(
            "--estimation",
            required=True,
            help="JSON file declaring the parameter (`estimand` and `policy`)",
        )
        parser.add_argument("--treatment")
        parser.add_argument(
            "--output-dir",
            default="estimates",
            help="where parameter_estimation.json, or "
            "parameter_estimation_refusal.json with why, is written",
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Writes the estimate and logs each parameter with its interval.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            BlockedError: If the estimate is refused; the reasons are in
                `parameter_estimation_refusal.json` in `--output-dir`.
        """
        loaded = estimation.Declaration.load(args.estimation)
        estimand = cast("parameter_estimation.Estimand", loaded.estimand)
        policy = loaded.policy
        declared = project.Project(
            data=args.data,
            target=estimand.outcome,
            treatment=args.treatment,
            estimand=estimand,
            policy=policy,
            directory=args.output_dir,
        )
        folder = pathlib.Path(args.output_dir)
        try:
            found = declared.estimate(folder)
        except estimation.REFUSALS as error:
            raise errors.BlockedError(
                f"parameter estimation refused: {error}",
                {"record": str(folder / estimation.REFUSAL)},
            ) from error
        found.announce()
        logger.info("estimate: %s", folder / estimation.REPORT)
        return command.EXIT_OK


class Resumption(command.Command):
    """Continues an interrupted run."""

    name = "resume"
    help = "continue a cancelled, failed or crashed run, reusing its trials"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the run directory argument.

        Args:
            parser: The argument parser of this command.
        """
        parser.add_argument("run_directory")

    def execute(self, args: argparse.Namespace) -> int:
        """Resumes the run and logs the result summary and run directory.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ArtifactError: If the run directory, or a file the resume reads
                from it, cannot be found.
        """
        try:
            result = project.Project.resume(args.run_directory)
        except FileNotFoundError as error:
            raise errors.ArtifactError(str(error)) from error
        logger.info("%s", result.summary())
        logger.info("artifacts: %s", result.directory)
        return command.EXIT_OK


class Backtest(command.Command):
    """Backtests the forecast families on a series file from rolling origins.

    The series is `--target` over `--time`, one per `--group` value; every
    family of `scmle.evaluation.forecasting.Spec.contenders` is refitted at each
    of `--folds` origins and scored on the `--horizon` rows after it
    (`scmle.evaluation.forecasting.Backtest.run`). Nothing is trained for later
    use.
    """

    name = "backtest"
    help = (
        "compare the forecast families on a series by rolling-origin "
        "backtest, or say why the series cannot be backtested"
    )

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the data, series, origin and output options.

        Args:
            parser: The argument parser of this command.
        """
        parser.add_argument("data", help="CSV or Parquet file")
        parser.add_argument(
            "--target", required=True, help="the series value column"
        )
        parser.add_argument("--time", required=True, help="the time column")
        parser.add_argument(
            "--group", help="the entity column of a panel of series"
        )
        parser.add_argument(
            "--horizon", type=int, required=True, help="rows forecast ahead"
        )
        parser.add_argument("--period", type=int, help="rows per season")
        parser.add_argument(
            "--lags", type=int, nargs="+", default=[], metavar="ROWS"
        )
        parser.add_argument(
            "--windows", type=int, nargs="+", default=[], metavar="ROWS"
        )
        parser.add_argument(
            "--folds", type=int, default=5, help="forecast origins"
        )
        parser.add_argument(
            "--rolling-horizon",
            type=int,
            help="rows of the whole table between origins (default: one "
            "horizon of time points)",
        )
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument(
            "--output", help="JSON file the backtest is written to"
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Backtests the series and logs each family's scaled error.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            BlockedError: If the series is too short for the origins
                (`forecast.origins`) or a family cannot learn from the
                history before an origin (`forecast.gather`).
        """
        spec = tasks.Config(
            data=tasks.Dataset(
                uri=str(args.data),
                target=args.target,
                time=args.time,
                group=args.group,
                horizon=args.horizon,
                period=args.period,
                lags=args.lags,
                windows=args.windows,
            ),
            validation=tasks.Validation(
                folds=args.folds, seed=args.seed, horizon=args.rolling_horizon
            ),
            task="forecast",
        )
        found = forecasting.Backtest.run(spec, tabular.Loader().load(args.data))
        for score in found.scores:
            logger.info(
                "%s: MASE %.4g, p = %s against %s",
                score.name,
                score.overall,
                "-" if score.pvalue is None else f"{score.pvalue:.3g}",
                found.baseline,
            )
        logger.info(
            "best of %d origin(s) %d step(s) ahead: %s",
            len(found.origins),
            found.horizon,
            found.best(),
        )
        if args.output is not None:
            pathlib.Path(args.output).write_text(
                found.serialize(), encoding="utf-8", newline="\n"
            )
            logger.info("backtest: %s", args.output)
        return command.EXIT_OK
