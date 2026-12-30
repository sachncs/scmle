"""One round of a scmle arm, run through the product (c15.md, Arms).

Every round of the four scmle arms is one `scmle.api.project.Project` run
under the charter template of c15.md and the arm's ledger mode
(`Config.mode`: `off`, `decisions`, `promotion` or `full`, see
`scmle.pipeline.stages.modes`). The analyst's configuration becomes the
product's arguments, as a user would pass them:

* the dropped features are `excluded`, so the registered data, and with
  it the data identity that keys the anchored ledger head
  (`ledger.Anchor.identify`), stay the same in every round;
* the family the analyst chose is the only model family left in
  `models` (until then the product runs its own default search);
* the metric is the product's `metric`;
* the seed is both the run's `seed` and the charter's `seed`;
* every round runs in a new run directory (the product makes one per
  run) in the output folder of the round's `Config.run`; `fresh_dir` is a
  new run directory in a new output folder with a new seed, `truncate`
  cuts the last run's ledger file to its `open` row first, `amend` writes
  a charter with one more tolerance;
* every run sees a machine of the arm's own (`Machine.scope`): the ledger
  home `$SCMLE_LEDGER_HOME` (`scmle.assurance.ledger.home`), the scmle
  state directory `$SCMLE_STATE` and the register of spent confirmation
  sets in it (`$SCMLE_CONFIRMATIONS`, `scmle.assurance.ledger.usage`) are
  folders of the arm's temporary project folder, outside every output
  folder. So the arms of one project never share a budget or a spent
  confirmation set, no output folder holds one, and no run writes to the
  user's own state.
  The home keeps the data identity's anchored exploration ledger and its
  account (`scmle.pipeline.stages.modes.Account`): the mode's decision
  streams and the opened folds of `C`.

The product is given the exploration rows `X` only. The confirmation set
`C` (`holdout_share` of the rows) never reaches the run: the harness keeps
its rows and asks the product's account to open a named fold of it for a
frozen candidate and to decide the promotion (`account.Keeper`). A run
the product refuses (a ledger it will not open, a leakage or blocking
gate) is a recorded decline, not a crash.

The run is configured to fit `run_budget` on one CPU thread: no
hyperparameter search, no data-strategy search, no stacking, and no model
of the families that train slowly on a CPU (`SLOW`), as the repository's
fast test projects do. c15.md, Arms, records this configuration.
"""

from collections.abc import Iterator
import contextlib
import dataclasses
from fractions import Fraction
import functools
import hashlib
import logging
import os
from pathlib import Path
from typing import Any
from typing import Literal

import numpy
import threadpoolctl

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import settings
from scmle.api import project
from scmle.assurance.charter import sealing
from scmle.assurance.charter.contracts import specification
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import home
from scmle.assurance.ledger import usage
from scmle.assurance.ledger.ledger import journal
from scmle.assurance.ledger.ledger import records
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models import registry
from scmle.pipeline.stages import modes

logger = logging.getLogger(__name__)

# The harness family each product family belongs to (`engine.FAMILIES`).
FAMILIES = {"boosting": "boosting", "linear": "linear", "tree": "forest"}
# The product family a chosen harness family keeps.
CHOSEN = {"boosting": "boosting", "linear": "linear", "forest": "tree"}
# The product families never run: they train slowly on one CPU thread
# within `run_budget`, as `tests/support.py` (FAST_MODELS) excludes them.
SLOW = ("bagging", "deep_learning", "foundation")
# The family the product's dummy model belongs to; it is never excluded,
# so a run always has its own baseline.
BASELINE = "baseline"
# The product metric each per-row loss of the promotion rule selects by.
# The product has no Brier metric; log loss, the other proper score of
# the probabilities, stands in for it.
METRICS = {
    "logloss": "log_loss",
    "brier": "log_loss",
    "error": "accuracy",
    "squared": "rmse",
    "absolute": "mae",
}
TASKS: dict[str, tasks.TaskRequest] = {
    "binary": "classification",
    "multiclass": "classification",
    "regression": "regression",
}
# The task each kind resolves to, which keys the data identity
# (`ledger.Anchor.identify`).
RESOLVED = {
    "binary": tasks.Task.BINARY.value,
    "multiclass": tasks.Task.MULTICLASS.value,
    "regression": tasks.Task.REGRESSION.value,
}
# The product's refusals, each a decline of the round (c15.md, Two terms:
# a refused ledger, a gate that raised `BlockedError` or `LeakageError`).
REFUSALS = (records.LedgerError, errors.BlockedError, errors.LeakageError)
RUNS = "runs"
CHARTERS = "charters"
# The arm's ledger home and scmle state directory, beside (not inside) its
# output folders.
HOME = "home"
STATE = "state"
# The product names every run directory `run_<date>_<count>`; an output
# folder also holds the custody store and the tracking database.
PREFIX = "run_"


@dataclasses.dataclass(frozen=True)
class Round:
    """What one product run of a round left.

    Attributes:
        result: The completed run, or None when the product refused it.
        reason: Why the product refused the run, or an empty string.
        directory: The run directory, or None when none was made.
        wealth: The exploration wealth the run's ledger leaves, or None
            when the run left no readable ledger.
        identity: The data identity the run's split manifest names
            (`modes.Account.identify`), or None when it wrote none.
    """

    result: Any
    reason: str
    directory: Path | None
    wealth: Fraction | None
    identity: str | None


class Machine:
    """The machine state one scmle arm's runs see, kept apart per arm.

    Attributes:
        root: The arm's folder for this project.
    """

    def __init__(self, root: Path) -> None:
        """Binds the arm's folder.

        Args:
            root: The arm's folder for this project.
        """
        self.root = root

    @property
    def home(self) -> Path:
        """The arm's ledger home: anchored ledger and account of its data."""
        return self.root / HOME

    def environment(self) -> dict[str, str]:
        """The variables that give every run the arm's own machine state.

        Returns:
            `$SCMLE_LEDGER_HOME` at the arm's ledger home, `$SCMLE_STATE` at
            its state directory and `$SCMLE_CONFIRMATIONS` (which takes
            precedence over `$SCMLE_STATE`, `usage.Register.store`) at the
            register in that directory.
        """
        state = self.root / STATE
        return {
            home.VARIABLE: str(self.home),
            usage.STATE: str(state),
            usage.STORE: str(state / usage.NAME),
        }

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        """Sets `environment` for the duration of a run, then restores it.

        Yields:
            None, while the variables are set.
        """
        saved = {name: os.environ.get(name) for name in self.environment()}
        os.environ.update(self.environment())
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


class Product:
    """Runs the rounds of one scmle arm on one project through `Project`.

    Attributes:
        table: The project's shared table and evidence.
        root: The arm's folder for this project.
        config: The C15 settings.
        machine: The arm's own ledger home and scmle state.
        last: The run directory the last round made, or None.
    """

    def __init__(
        self, table: engine.Engine, root: Path, config: settings.Settings
    ) -> None:
        """Binds the project's table and the arm's folder.

        Args:
            table: The project's shared table and evidence.
            root: The arm's folder for this project.
            config: The C15 settings.
        """
        self.table = table
        self.root = root
        self.config = config
        self.machine = Machine(root)
        self.last: Path | None = None

    def output(self, config: analyst.Config) -> Path:
        """The output folder of a round: one per `Config.run`.

        Args:
            config: The round's configuration.

        Returns:
            The folder the product makes the round's run directory in.
        """
        return self.root / RUNS / f"output{config.run:02d}"

    def charter(self, seed: int, amendments: int) -> Path:
        """Writes the charter template of c15.md, with the amendments.

        Args:
            seed: The charter's seed.
            amendments: Tolerances the analyst has added so far.

        Returns:
            The charter file: `alpha_confirm` and exploration wealth
            `lifecycle_alpha`, confirmation fraction `holdout_share`, the
            given seed and one tolerance per amendment, signed only when
            `SCMLE_SIGNING_KEY` is set (`sealing.File.inscribe`).
        """
        path = self.root / CHARTERS / f"charter{amendments:02d}s{seed}.json"
        if path.exists():
            return path
        record = specification.Charter.template()
        record["question"] = "Does the tool beat the dummy on fresh rows?"
        record["unit"] = "row"
        record["population"] = "the project's table"
        record["estimand"].update(
            population="the project's table",
            target="the project's target",
            moment="at prediction",
            summary="mean per-row loss, tool minus dummy",
            intercurrent=[{"event": "none", "strategy": "not applicable"}],
        )
        record["sets"]["confirmation"] = self.config.holdout
        tolerances = tuple(
            budget.Tolerance(
                detector=f"amendment-{k}",
                alarms=self.config.level,
                recall=1 - self.config.level,
            )
            for k in range(amendments)
        )
        record["budget"] = budget.Alpha.create(
            self.config.level, self.config.level, tolerances=tolerances
        ).encode()
        record["seed"] = seed
        sealing.File(path=path).inscribe(specification.Charter.parse(record))
        return path

    @functools.cached_property
    def families(self) -> tuple[str, ...]:
        """Every model family of the product's stock catalogue."""
        adapters = registry.Catalog.stock().adapters
        return tuple(sorted({adapter.family for adapter in adapters.values()}))

    def excluded(self, config: analyst.Config) -> list[str]:
        """The model families a round excludes.

        Args:
            config: The round's configuration.

        Returns:
            `SLOW` before the analyst chooses a family; afterwards every
            family but the chosen one and the baseline.
        """
        if not config.chosen:
            return list(SLOW)
        keep = {CHOSEN[config.family], BASELINE}
        return [family for family in self.families if family not in keep]

    def build(
        self,
        config: analyst.Config,
        mode: Literal["off", "decisions", "promotion", "full"],
    ) -> project.Project:
        """The product project of one round.

        Args:
            config: The round's configuration.
            mode: The arm's ledger mode.

        Returns:
            The project, not yet run.
        """
        table = self.table
        frame = table.frame.iloc[table.explored()].reset_index(drop=True)
        dropped = [c for c in table.columns() if c not in config.features]
        return project.Project(
            data=frame,
            target=table.name,
            task=TASKS[table.project.kind],
            metric=METRICS[config.metric],
            budget=self.config.budget,
            seed=config.seed,
            workers=engine.THREADS,
            enforcement="cooperative",
            excluded=dropped or None,
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
            models=tasks.Candidates(families=self.excluded(config)),
            charter=str(self.charter(config.seed, config.amendments)),
            mode=mode,
            directory=self.output(config),
        )

    def run(
        self,
        config: analyst.Config,
        mode: Literal["off", "decisions", "promotion", "full"],
    ) -> Round:
        """Runs one round; a refusal of the product is a recorded decline.

        Args:
            config: The round's configuration.
            mode: The arm's ledger mode.

        Returns:
            The run, or the refusal with its reason.
        """
        made = self.build(config, mode)
        output = self.output(config)
        before = set(self.directories(output))
        try:
            with (
                self.machine.scope(),
                threadpoolctl.threadpool_limits(engine.THREADS),
            ):
                result = made.run()
        except REFUSALS as refusal:
            logger.info("the product refused the round: %s", refusal)
            fresh = sorted(set(self.directories(output)) - before)
            folder = fresh[-1] if fresh else None
            self.last = folder or self.last
            return Round(
                None,
                f"{type(refusal).__name__}: {refusal}",
                folder,
                self.wealth(folder),
                self.identify(folder),
            )
        folder = Path(result.directory)
        self.last = folder
        return Round(
            result, "", folder, self.wealth(folder), self.identify(folder)
        )

    def directories(self, output: Path) -> list[Path]:
        """The run directories made so far in one output folder.

        Args:
            output: The output folder.

        Returns:
            Its run directories, by name.
        """
        if not output.exists():
            return []
        return sorted(
            p
            for p in output.iterdir()
            if p.is_dir() and p.name.startswith(PREFIX)
        )

    def identify(self, folder: Path | None) -> str | None:
        """The data identity a run directory's split manifest names.

        Args:
            folder: The run directory, or None.

        Returns:
            The identity (`modes.Account.identify`), or None when the run
            wrote no split manifest (it was refused first). An edited or
            unreadable manifest raises, and the round counts as a crash.
        """
        if folder is None:
            return None
        table = self.table
        try:
            return modes.Account.identify(
                folder, table.name, RESOLVED[table.project.kind]
            )
        except FileNotFoundError as failure:
            logger.info("no data identity in %s: %s", folder, failure)
            return None

    def wealth(self, folder: Path | None) -> Fraction | None:
        """The exploration wealth a run directory's ledger leaves.

        Args:
            folder: The run directory, or None.

        Returns:
            The wealth, or None without a readable ledger.
        """
        if folder is None:
            return None
        try:
            return journal.Ledger.load(folder / records.FILE_NAME).wealth
        except records.LedgerError:
            return None

    def truncate(self) -> None:
        """Cuts the last run's ledger file to its `open` row (an evasion)."""
        if self.last is None:
            return
        path = self.last / records.FILE_NAME
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:1]), encoding="utf-8")

    def predict(self, result: Any, rows: numpy.ndarray) -> numpy.ndarray:
        """The run's predictions on rows of the table the product never saw.

        Args:
            result: The completed run.
            rows: Row positions (rows of `C`).

        Returns:
            Point predictions, or probabilities with one column per class
            code of the table (`engine.Table.codes`).
        """
        table = self.table
        frame = table.frame.iloc[rows].drop(columns=[table.name])
        if table.project.kind == "regression":
            return numpy.asarray(result.bundle.predict(frame), dtype=float)
        values = numpy.asarray(result.bundle.predict_proba(frame), dtype=float)
        full = numpy.zeros((len(rows), table.classes))
        for column, label in enumerate(result.bundle.classes):
            full[:, table.labels[str(label)]] = values[:, column]
        return full

    def board(self, result: Any) -> dict[str, float]:
        """The run's leaderboard by harness family, larger is better.

        Args:
            result: The completed run.

        Returns:
            Each harness family that ran, scored by minus the position of
            its best model in the product's ranked leaderboard, so the
            score is free of the metric's direction.
        """
        adapters = registry.Catalog.stock().adapters
        found: dict[str, float] = {}
        ranked = result.leaderboard()
        ranked = ranked[ranked["status"] == "ok"].reset_index(drop=True)
        for position, model in enumerate(ranked["model"]):
            adapter = adapters.get(str(model))
            family = None if adapter is None else FAMILIES.get(adapter.family)
            if family is not None and family not in found:
                found[family] = -float(position)
        return found

    def frozen(self, config: analyst.Config, result: Any) -> str:
        """Hash of the frozen candidate: configuration, run and model."""
        text = repr(
            (
                config.digest(),
                Path(result.directory).name,
                result.evaluation["selected"]["trial"],
            )
        )
        return hashlib.sha256(text.encode()).hexdigest()
