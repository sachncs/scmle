"""Artifact-backed execution boundary for reliability fault evidence."""

from collections.abc import Callable
import dataclasses
import hashlib
import logging
import pathlib

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import reliability

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Emission:
    """One artifact emitted by an injected reliability scenario.

    The harness does not inject process death, disk pressure, or worker loss
    itself. The caller supplies the scenario-specific executor. This boundary
    makes the executor's output durable, content-addressed, and compatible
    with the release-blocking reliability registry.

    Attributes:
        kind: The evidence type, a path-safe name.
        content: The artifact's bytes.
        outcome: The outcome the scenario observed.
        observation: What the executor saw.
    """

    kind: str
    content: bytes
    outcome: reliability.Outcome
    observation: str

    def __post_init__(self) -> None:
        """Checks that the evidence can be persisted and reviewed.

        Raises:
            KindError: If `outcome` is not an `Outcome`.
            InputError: If the evidence type is blank or not a path-safe name,
                the content is not non-empty bytes, or the observation is blank.
        """
        if not self.kind.strip():
            raise errors.InputError("evidence_type must not be empty")
        if "/" in self.kind or "\\" in self.kind:
            raise errors.InputError("evidence_type must be a path-safe name")
        content: object = self.content  # may be any value from a caller
        if not isinstance(content, bytes) or not content:
            raise errors.InputError("content must be non-empty bytes")
        if not isinstance(self.outcome, reliability.Outcome):
            raise errors.KindError("observed_outcome must be Outcome")
        if not self.observation.strip():
            raise errors.InputError("observation must not be empty")


class Harness:
    """Persist executor output and update one reliability plan scenario."""

    def __init__(
        self,
        registry: reliability.Registry,
        root: str | pathlib.Path,
        execution: str,
        reviewer: str,
        recorded: str,
    ) -> None:
        """Initializes a harness with explicit evidence identity.

        Args:
            registry: The plan registry that receives the evidence.
            root: Directory the evidence files are written to; it is
                created if missing.
            execution: Identifier of this execution; it must be a path-safe
                name.
            reviewer: Who records the evidence.
            recorded: When the evidence is recorded.

        Raises:
            TypeError: If `registry` is not a `Registry`.
            ValueError: If the execution id, reviewer or time is blank, or the
                execution id is not a path-safe name.
        """
        if not isinstance(registry, reliability.Registry):
            raise errors.KindError("registry must be Registry")
        identity: tuple[tuple[str, object], ...] = (
            ("execution_id", execution),
            ("reviewer", reviewer),
            ("recorded_at", recorded),
        )
        for name, value in identity:
            if not isinstance(value, str) or not value.strip():
                raise errors.InputError(f"{name} must not be empty")
        if "/" in execution or "\\" in execution:
            raise errors.InputError("execution_id must be a path-safe name")
        self.registry = registry
        self.root = pathlib.Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.execution = execution
        self.reviewer = reviewer
        self.recorded = recorded

    def run(
        self,
        scenario: reliability.Contingency,
        executor: Callable[[reliability.Contingency], tuple[Emission, ...]],
    ) -> reliability.Plan:
        """Runs an injected executor and records durable evidence.

        The executor must return one artifact for each evidence requirement
        declared by the scenario. Evidence missing for a requirement leaves
        the scenario ``INCONCLUSIVE`` (``FAILED`` if another artifact reports
        an unsafe outcome); evidence of an undeclared type is refused before
        anything is written. Neither becomes a passing release claim by
        omission. Each artifact is written under `root` before the
        registry records the evidence, so files remain if the registry then
        refuses it (for example an empty tuple, or an ``inconclusive``
        outcome on a complete set); a scenario the registry has no plan for
        raises `KeyError`.

        Args:
            scenario: The fault scenario to run.
            executor: Called with the scenario; returns the evidence artifacts
                as a tuple.

        Returns:
            The scenario's plan, updated with the recorded evidence.

        Raises:
            ReliabilityError: If the executor fails.
            TypeError: If `scenario` is not a `Contingency` or the executor
                does not return a tuple of `Emission` values.
            ValueError: If the executor returns duplicate evidence types or
                types the scenario does not declare; nothing is published.
        """
        if not isinstance(scenario, reliability.Contingency):
            raise errors.KindError("scenario must be Contingency")
        try:
            artifacts: object = executor(scenario)  # an injected callable
        except Exception as error:
            raise errors.ReliabilityError(
                "fault executor failed before evidence was recorded",
                {"scenario": scenario.value, "execution_id": self.execution},
            ) from error
        evidence: list[reliability.Evidence] = []
        for artifact in self.check(scenario, artifacts):
            path = self.root / (
                f"{self.execution}-{scenario.value}-{artifact.kind}.bin"
            )
            durability.disk.write(path, artifact.content)
            evidence.append(
                reliability.Evidence(
                    kind=artifact.kind,
                    execution=self.execution,
                    uri=path.as_uri(),
                    digests={"artifact": self.digest(path)},
                    outcome=artifact.outcome,
                    recorded=self.recorded,
                    reviewer=self.reviewer,
                    observation=artifact.observation,
                )
            )
        logger.info(
            "recorded %d evidence artifacts for scenario %s",
            len(evidence),
            scenario.value,
        )
        return self.registry.log(scenario, tuple(evidence))

    def check(
        self, scenario: reliability.Contingency, artifacts: object
    ) -> tuple[Emission, ...]:
        """Checks an executor's artifacts against the scenario's contract.

        Args:
            scenario: The fault scenario that ran.
            artifacts: What the executor returned.

        Returns:
            The artifacts, each of a distinct declared evidence type.

        Raises:
            KindError: If `artifacts` is not a tuple of `Emission` values.
            InputError: If an evidence type repeats or the scenario does not
                declare it.
        """
        if not isinstance(artifacts, tuple) or not all(
            isinstance(item, Emission) for item in artifacts
        ):
            raise errors.KindError("executor must return Emission values")
        requirements = self.registry.plans[scenario].requirements
        kinds = tuple(item.kind for item in artifacts)
        if len(kinds) != len(set(kinds)):
            raise errors.InputError(
                "executor returned duplicate evidence types; "
                "no artifacts were published"
            )
        unexpected = sorted(set(kinds) - set(requirements))
        if unexpected:
            raise errors.InputError(
                "executor evidence does not match the scenario contract; "
                "no artifacts were published ("
                f"unexpected={','.join(unexpected)}"
                ")"
            )
        return artifacts

    @staticmethod
    def digest(path: str | pathlib.Path) -> str:
        """Returns the SHA-256 digest of a persisted evidence artifact.

        Args:
            path: The artifact file.

        Returns:
            The hex digest of the file's bytes.
        """
        digest = hashlib.sha256()
        with pathlib.Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
