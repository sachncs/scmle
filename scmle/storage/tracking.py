"""MLflow tracking adapter (`tracking` extra).

Maps scmle's run / trial / lineage records onto MLflow runs: one parent run
per scmle run and one child run per trial, so the MLflow UI and registry can
be used without changing how runs are executed.
"""

import abc
import dataclasses
import json
import logging
import math
import pathlib
from typing import Any
from typing import cast
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.storage import stores

logger = logging.getLogger(__name__)

RUN_TAG = "scmle.run_id"
LINEAGE_ARTIFACTS = frozenset({"config_json", "artifacts"})
PARENT_TAG = "mlflow.parentRunId"
TERMINAL = {
    "COMPLETED": "FINISHED",
    "FAILED": "FAILED",
    "CANCELLED": "KILLED",
    "BLOCKED": "FAILED",
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Field(abc.ABC):
    """One run field and how MLflow records it.

    A subclass names the fields it records in `names` and registers itself
    for them; any other field is a `Tag`.

    Attributes:
        kinds: Field name to the subclass that records it.
        names: The field names a subclass records.
        name: The field name.
        value: The field value.
    """

    kinds: ClassVar[dict[str, type["Field"]]] = {}
    names: ClassVar[frozenset[str]] = frozenset()

    name: str
    value: Any

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass for each name it records.

        Args:
            **kwargs: Passed on to the base class.
        """
        super(Field, cls).__init_subclass__(**kwargs)
        for name in cls.names:
            Field.kinds[name] = cls

    @classmethod
    def wrap(cls, name: str, value: Any) -> "Field":
        """Builds the field of the kind registered for a name.

        Args:
            name: The field name.
            value: The field value.

        Returns:
            The registered kind's field, or a `Tag` for an unregistered name.
        """
        return cls.kinds.get(name, Tag)(name=name, value=value)

    def text(self) -> str:
        """The value as text: a dict as JSON, anything else through `str`.

        Returns:
            The text MLflow stores.
        """
        return (
            json.dumps(self.value)
            if isinstance(self.value, dict)
            else str(self.value)
        )

    @abc.abstractmethod
    def log(self, client: Any, parent: str) -> None:
        """Records the field on a run.

        Args:
            client: The MLflow client.
            parent: The MLflow run id.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tag(Field):
    """A field recorded as a `scmle.<name>` tag."""

    def log(self, client: Any, parent: str) -> None:
        """Sets the tag.

        Args:
            client: The MLflow client.
            parent: The MLflow run id.
        """
        client.set_tag(parent, f"scmle.{self.name}", self.text())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metric(Field):
    """The cross-validated score, recorded as a metric when it is set."""

    names: ClassVar[frozenset[str]] = frozenset({"cv_score"})

    def log(self, client: Any, parent: str) -> None:
        """Logs the metric, or a tag when the value is None.

        Args:
            client: The MLflow client.
            parent: The MLflow run id.
        """
        if self.value is None:
            Tag(name=self.name, value=self.value).log(client, parent)
            return
        client.log_metric(parent, self.name, float(self.value))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metrics(Field):
    """Test metrics, each non-NaN entry logged as a `test.<key>` metric."""

    names: ClassVar[frozenset[str]] = frozenset({"test_metrics"})

    def log(self, client: Any, parent: str) -> None:
        """Logs each metric; the value may be a dict or a JSON string.

        Args:
            client: The MLflow client.
            parent: The MLflow run id.
        """
        metrics = (
            self.value
            if isinstance(self.value, dict)
            else json.loads(cast("str", self.value))
        )
        for key, number in metrics.items():
            if not math.isnan(float(number)):
                client.log_metric(parent, f"test.{key}", float(number))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Artifact(Field):
    """A lineage field, logged as a JSON text artifact."""

    names: ClassVar[frozenset[str]] = LINEAGE_ARTIFACTS

    def log(self, client: Any, parent: str) -> None:
        """Logs the artifact `<name>.json`.

        Args:
            client: The MLflow client.
            parent: The MLflow run id.
        """
        client.log_text(parent, self.text(), f"{self.name}.json")


class Mlflow(stores.Store):
    """Experiment store backed by an MLflow tracking server or database."""

    def __init__(
        self, tracking_uri: str | None = None, experiment: str = "scmle"
    ) -> None:
        """Connects to MLflow.

        Args:
            tracking_uri: MLflow tracking URI (for example
                `sqlite:///mlflow.db` or an http server); None uses the
                library default.
            experiment: Experiment name (created if needed).

        Raises:
            ConfigError: If MLflow is not installed.
        """
        try:
            import mlflow  # noqa: PLC0415 -- optional dependency  # pyright: ignore[reportMissingImports]  # optional extra, imported lazily and guarded; not installed in the type-check environment
            from mlflow import tracking  # noqa: PLC0415 -- optional dependency  # pyright: ignore[reportMissingImports]  # optional extra, imported lazily and guarded; not installed in the type-check environment
        except ImportError as error:
            logger.debug("refused Mlflow: the tracking extra is missing")
            raise errors.ConfigError(
                "Mlflow needs the 'tracking' extra (mlflow)"
            ) from error
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        self.client = tracking.MlflowClient(tracking_uri)
        existing = self.client.get_experiment_by_name(experiment)
        self.experiment = (
            existing.experiment_id
            if existing is not None
            else self.client.create_experiment(
                experiment,
                artifact_location=self.locate(tracking_uri),
            )
        )
        self.parents: dict[str, str] = {}

    @staticmethod
    def locate(tracking_uri: str | None) -> str | None:
        """Keeps artifacts beside a SQLite store instead of the working dir.

        Args:
            tracking_uri: The MLflow tracking URI.

        Returns:
            A directory URI next to the database file, or None to use the
            MLflow default (servers and file stores decide for themselves).
        """
        prefix = "sqlite:///"
        if not tracking_uri or not tracking_uri.startswith(prefix):
            return None
        database = pathlib.Path(tracking_uri[len(prefix) :])
        return (
            (database.parent / f"{database.stem}-artifacts").resolve().as_uri()
        )

    def climb(self, run_id: str) -> str | None:
        """Finds the MLflow run of a scmle run, across processes.

        The answer is cached after the first lookup; otherwise MLflow is
        searched for a run tagged with the scmle run id and kind `run`.

        Args:
            run_id: Identifier of the scmle run.

        Returns:
            The MLflow run id of the parent run, or None if no such run exists.
        """
        if run_id in self.parents:
            return self.parents[run_id]
        found = self.client.search_runs(
            [self.experiment],
            f"tags.`{RUN_TAG}` = '{run_id}' and tags.`scmle.kind` = 'run'",
        )
        if found:
            self.parents[run_id] = found[0].info.run_id
            return self.parents[run_id]
        return None

    def commence(
        self, run_id: str, config_hash: str, run_dir: str, started_at: str
    ) -> None:
        """Creates the parent run, or reuses it when resuming.

        The parent run's `scmle.state` tag is set to `CREATED` in either case.

        Args:
            run_id: Identifier of the scmle run.
            config_hash: Hash of the run configuration, stored as a tag.
            run_dir: Run directory, stored as a tag.
            started_at: Start timestamp, stored as a tag.
        """
        parent = self.climb(run_id)
        if parent is None:
            created = self.client.create_run(
                self.experiment,
                run_name=run_id,
                tags={
                    RUN_TAG: run_id,
                    "scmle.kind": "run",
                    "scmle.config_hash": config_hash,
                    "scmle.run_dir": run_dir,
                    "scmle.started_at": started_at,
                },
            )
            parent = created.info.run_id
            self.parents[run_id] = parent
        self.client.set_tag(parent, "scmle.state", "CREATED")

    def revise(self, run_id: str, **fields: Any) -> None:
        """Maps fields to tags, metrics and run status.

        Each field is recorded by the `Field` kind registered for its name:
        `cv_score` and each `test_metrics` entry (non-NaN) become metrics; the
        fields in `LINEAGE_ARTIFACTS` are logged as JSON text artifacts; any
        other field becomes a `scmle.<name>` tag. A `state` field in `TERMINAL`
        also ends the MLflow run with the mapped status. Nothing happens if the
        run is unknown.

        Args:
            run_id: Identifier of the scmle run.
            **fields: Run fields to record. `test_metrics` may be a dict or a
                JSON string.
        """
        parent = self.climb(run_id)
        if parent is None:
            return
        for name, value in fields.items():
            Field.wrap(name, value).log(self.client, parent)
        state = fields.get("state")
        if state in TERMINAL:
            self.client.set_terminated(parent, TERMINAL[state])

    def transcribe(self, run_id: str, trial: experiments.Trial) -> None:
        """Logs a trial as a child run of the parent run.

        Does nothing if the parent run is unknown. The child run is ended as
        `FINISHED` when the trial status is `ok` or `pruned`, otherwise
        `FAILED`.

        Args:
            run_id: Identifier of the scmle run the trial belongs to.
            trial: The trial result to log.
        """
        parent = self.climb(run_id)
        if parent is None:
            return
        child = self.client.create_run(
            self.experiment,
            run_name=trial.identifier,
            tags={
                PARENT_TAG: parent,
                RUN_TAG: run_id,
                "scmle.kind": "trial",
                "scmle.trial_id": trial.identifier,
                "scmle.model": trial.model,
                "scmle.strategy": trial.strategy,
                "scmle.status": str(trial.status),
                "scmle.error": trial.error[:250],
            },
        )
        child_id = child.info.run_id
        self.client.log_param(child_id, "model", trial.model)
        self.client.log_param(child_id, "strategy", trial.strategy)
        for key, value in trial.params.items():
            self.client.log_param(child_id, f"param.{key}", str(value)[:250])
        if trial.score == trial.score:
            self.client.log_metric(
                child_id, trial.metric or "score", trial.score
            )
            self.client.log_metric(child_id, "score_std", trial.deviation)
        self.client.log_metric(child_id, "fit_seconds", trial.seconds)
        self.client.set_terminated(
            child_id,
            "FINISHED" if str(trial.status) in ("ok", "pruned") else "FAILED",
        )

    def runs(self) -> list[dict[str, Any]]:
        """Lists scmle parent runs, newest first.

        Returns:
            One dict per run with `run_id`, `state`, `mlflow_run_id` and the
            run's logged metrics.
        """
        found = self.client.search_runs(
            [self.experiment],
            "tags.`scmle.kind` = 'run'",
            order_by=["attributes.start_time DESC"],
        )
        return [
            {
                "run_id": r.data.tags[RUN_TAG],
                "state": r.data.tags.get("scmle.state", ""),
                "mlflow_run_id": r.info.run_id,
                **r.data.metrics,
            }
            for r in found
        ]

    def trials(self, run_id: str) -> list[dict[str, Any]]:
        """Lists the trials of a run in trial-id order.

        Args:
            run_id: Identifier of the scmle run.

        Returns:
            One dict per trial with `trial_id`, `model_name`, `strategy`,
            `status` and the trial's logged metrics, sorted by `trial_id`.
        """
        found = self.client.search_runs(
            [self.experiment],
            f"tags.`{RUN_TAG}` = '{run_id}' and tags.`scmle.kind` = 'trial'",
        )
        rows = [
            {
                "trial_id": r.data.tags["scmle.trial_id"],
                "model_name": r.data.tags["scmle.model"],
                "strategy": r.data.tags["scmle.strategy"],
                "status": r.data.tags["scmle.status"],
                **r.data.metrics,
            }
            for r in found
        ]
        return sorted(rows, key=lambda row: row["trial_id"])

    def history(self) -> list[experiments.Precedent]:
        """Returns completed, fingerprinted runs for meta-learning.

        Returns:
            One record per run whose state is `COMPLETED` and which carries both
            a dataset fingerprint and a selected model. A missing score is NaN.
        """
        history = []
        for run in self.client.search_runs(
            [self.experiment],
            "tags.`scmle.kind` = 'run' and tags.`scmle.state` = 'COMPLETED'",
        ):
            tags = run.data.tags
            if (
                "scmle.fingerprint" not in tags
                or "scmle.selected_model" not in tags
            ):
                continue
            history.append(
                experiments.Precedent(
                    run=tags[RUN_TAG],
                    dataset=tags.get("scmle.dataset_id", ""),
                    digest=tags.get("scmle.data_hash", ""),
                    task=tags.get("scmle.task", ""),
                    metric=tags.get("scmle.metric", ""),
                    fingerprint=json.loads(tags["scmle.fingerprint"]),
                    model=tags["scmle.selected_model"],
                    strategy=tags.get("scmle.selected_strategy", "default"),
                    score=run.data.metrics.get("cv_score", float("nan")),
                )
            )
        return history
