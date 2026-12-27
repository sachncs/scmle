"""Replay verification: exact reproduction vs statistically comparable reruns.

Bit-for-bit reproduction cannot be guaranteed for every backend (threaded
libraries, GPUs), so a rerun is classified honestly:

* `exact`: identical configuration, data, split, trials, params and every
  fold score.
* `comparable`: same configuration, data, split and trial structure, and
  every trial's mean score within a tolerance of one fold standard deviation,
  with the same selected candidate.
* `different`: anything else, with the reasons.
"""

import dataclasses
import json
import logging
import pathlib
from typing import Any
from typing import Self

from scmle.artifacts import results
from scmle.contracts import experiments
from scmle.contracts import records
from scmle.contracts.data import provenance
from scmle.evaluation import parameter_estimation

logger = logging.getLogger(__name__)

EXACT = "exact"
COMPARABLE = "comparable"
DIFFERENT = "different"
TOLERANCE = 1.0
FLOOR = 1e-9


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Facts:
    """The comparable facts of a finished run.

    Attributes:
        config: The run configuration.
        dataset: The dataset manifest.
        split: The split fingerprint.
        trials: The `trials/trial_*.json` records in file-name order, at the
            current trial layout.
        selected: The selected model, its strategy and its parameters as
            sorted-key JSON text.
        environment: The environment lock text, empty if absent.
        estimation: The parameter-estimation report digest, None if the run
            has no such report.
    """

    config: dict[str, Any]
    dataset: dict[str, Any]
    split: Any
    trials: list[dict[str, Any]]
    selected: tuple[Any, ...]
    environment: str
    estimation: str | None = None

    @classmethod
    def read(cls, directory: str | pathlib.Path) -> Self:
        """Reads the comparable facts of a finished run from its directory.

        Args:
            directory: A completed run directory.

        Returns:
            The facts. The environment is empty when the run has no
            `environment.lock`, and the estimation digest is None when it has
            no `parameter_estimation.json`.

        Raises:
            OSError: If a required file is missing or unreadable.
            ValueError: If a required file is not valid JSON.
        """
        root = pathlib.Path(directory)
        trials = [
            cls.admit(json.loads(path.read_text(encoding="utf-8")))
            for path in sorted((root / "trials").glob("trial_*.json"))
        ]
        evaluation = results.Evaluation.read(
            json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
        )
        report = root / "parameter_estimation.json"
        digest = None
        if report.exists():
            digest = parameter_estimation.Estimation.read(report).digest()
        lock = root / "environment.lock"
        logger.debug("read %d trials of the run at %s", len(trials), root)
        return cls(
            config=json.loads(
                (root / "config.json").read_text(encoding="utf-8")
            ),
            dataset=json.loads(
                (root / "dataset_manifest.json").read_text(encoding="utf-8")
            ),
            split=evaluation["digests"]["split"],
            trials=trials,
            selected=(
                evaluation["selected"]["model"],
                evaluation["selected"]["strategy"],
                json.dumps(evaluation["selected"]["params"], sort_keys=True),
            ),
            environment=lock.read_text(encoding="utf-8")
            if lock.exists()
            else "",
            estimation=digest,
        )

    @classmethod
    def decode(cls, record: dict[str, Any]) -> Self:
        """Rebuilds facts from their encoded record.

        Args:
            record: A record written by `encode`; a missing
                `parameter_estimation` key means no estimation report.

        Returns:
            The facts.
        """
        return cls(
            config=record["config"],
            dataset=record["dataset"],
            split=record["split"],
            trials=record["trials"],
            selected=tuple(record["selected"]),
            environment=record["environment"],
            estimation=record.get("parameter_estimation"),
        )

    def encode(self) -> dict[str, Any]:
        """Writes the facts as a JSON-native record.

        Returns:
            A dict with the keys `config`, `dataset`, `split`, `trials`,
            `selected`, `environment` and `parameter_estimation`.
        """
        return {
            "config": self.config,
            "dataset": self.dataset,
            "split": self.split,
            "trials": self.trials,
            "selected": self.selected,
            "environment": self.environment,
            "parameter_estimation": self.estimation,
        }

    @staticmethod
    def admit(trial: records.Layout) -> records.Layout:
        """Checks a stored trial's version and drops its version key.

        Args:
            trial: A `trials/trial_*.json` record.

        Returns:
            The record with its keys (`identifier`, `model`, `score`,
            `deviation`, `folds`, ...) and no version key.
        """
        return records.Version(experiments.Trial.current, "Trial").strip(trial)

    @staticmethod
    def identify(trial: dict[str, Any]) -> tuple[Any, ...]:
        """Names the part of a trial that must not change between runs.

        Args:
            trial: A trial record.

        Returns:
            Its id, model name, strategy and key-sorted JSON parameters.
        """
        return (
            trial["identifier"],
            trial["model"],
            trial["strategy"],
            json.dumps(trial["params"], sort_keys=True),
        )

    def digest(self) -> Any:
        """Returns the data digest recorded in the dataset manifest.

        Returns:
            The manifest's `digests.data` value.
        """
        return records.Version(
            provenance.Manifest.current, provenance.Manifest.__name__
        ).load(self.dataset)["digests"]["data"]

    def compare(self, other: "Facts") -> tuple[list[str], list[str]]:
        """Compares what two runs must share before their scores are compared.

        Args:
            other: Facts of the rerun (these facts are the original run's).

        Returns:
            The reasons the runs differ (configuration, dataset, split,
            parameter-estimation evidence, executed trials) and the notes, which
            do not change the verdict (differing environments).
        """
        reasons: list[str] = []
        notes: list[str] = []
        if self.environment != other.environment:
            notes.append("environments differ; exact replay is not guaranteed")
        if self.config != other.config:
            reasons.append("configurations differ")
        if self.digest() != other.digest():
            reasons.append("datasets differ")
        if self.split != other.split:
            reasons.append("splits differ")
        if self.estimation != other.estimation:
            reasons.append("parameter-estimation evidence differs")
        if [self.identify(t) for t in self.trials] != [
            self.identify(t) for t in other.trials
        ]:
            reasons.append("the executed trials differ")
        return reasons, notes


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """Outcome of comparing two runs.

    Attributes:
        level: `exact`, `comparable` or `different`.
        reasons: Why the level is not `exact` (empty for `exact`).
        discrepancy: Largest absolute fold-score difference over the
            compared trials whose status matches; 0.0 for `exact`, and NaN
            when the runs differ before any trial is compared.
        compared: Number of trials compared (0 when the runs differ
            before any trial is compared).
        notes: Caveats, such as differing environments (they do not change
            the level).
    """

    level: str
    reasons: list[str]
    discrepancy: float
    compared: int
    notes: list[str]

    @classmethod
    def judge(
        cls,
        first: Facts,
        second: Facts,
        tolerance: float = TOLERANCE,
    ) -> Self:
        """Classifies a rerun against the original.

        Args:
            first: Facts of the original run.
            second: Facts of the rerun.
            tolerance: Allowed difference between a trial's mean scores, in
                units of the larger of the two trials' score standard
                deviations (floored at `FLOOR`), for a `comparable` verdict.

        Returns:
            `different` if the configuration, dataset hash, split, parameter
            estimation digest or executed trials (id, model, strategy, params)
            differ, if a trial's status changed, a mean moved beyond the
            tolerance, or a different candidate was selected. Otherwise
            `exact` if every fold score is identical, else `comparable`.
        """
        reasons, notes = first.compare(second)
        a, b = first.trials, second.trials
        if reasons:
            logger.info("rerun differs before any trial: %s", reasons)
            return cls(
                level=DIFFERENT,
                reasons=reasons,
                discrepancy=float("nan"),
                compared=0,
                notes=notes,
            )

        # The trials share their structure, so they pair up one to one; a
        # changed status is not comparable, and a changed fold score is
        # compared by the trial means against the larger score spread
        # (floored at `FLOOR`).
        largest, exact, comparable = 0.0, True, True
        for left, right in zip(a, b, strict=True):
            if left["status"] != right["status"]:
                was, now = left["status"], right["status"]
                reasons.append(f"{left['identifier']}: status {was} -> {now}")
                exact = False
                comparable = False
                continue
            gaps = [
                abs(x - y)
                for x, y in zip(left["folds"], right["folds"], strict=True)
            ]
            if gaps:
                largest = max(largest, *gaps)
            if left["folds"] != right["folds"]:
                exact = False
                allowed = tolerance * max(
                    left["deviation"], right["deviation"], FLOOR
                )
                if abs(left["score"] - right["score"]) > allowed:
                    comparable = False
                    reasons.append(
                        f"{left['identifier']}: mean score moved "
                        f"{abs(left['score'] - right['score']):.4g} "
                        f"(allowed {allowed:.4g})"
                    )
        if first.selected != second.selected:
            exact = False
            comparable = False
            reasons.append("a different candidate was selected")
        if exact:
            level = EXACT
        elif comparable:
            level = COMPARABLE
            reasons.append("fold scores differ within tolerance")
        else:
            level = DIFFERENT
        logger.info("rerun judged %s over %d trials", level, len(a))
        return cls(
            level=level,
            reasons=[] if exact else reasons,
            discrepancy=0.0 if exact else largest,
            compared=len(a),
            notes=notes,
        )
