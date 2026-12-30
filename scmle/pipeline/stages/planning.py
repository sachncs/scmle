"""The planning stage and the plan it devises."""

import dataclasses
import logging
from typing import ClassVar
from typing import Self

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.pipeline import engine
from scmle.pipeline import kinds
from scmle.pipeline import products
from scmle.pipeline import roster
import scmle.pipeline.planner
import scmle.pipeline.recommendations
import scmle.pipeline.rules
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import profiling
import scmle.runtime.state

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Blueprint(products.Kept):
    """The execution plan, the advice for the user and the capabilities.

    The capabilities are kept as what planning added to the run's registry
    (the extension-only keys it accepted) and the digest of the registry it
    checked the plan against, so the blueprint has a JSON form and a
    keyless resume restores it without unpickling (`record`, `rebuild`).

    Attributes:
        plan: The execution plan.
        recommendations: The advice derived from the profile.
        extensions: The keys planning registered as extension-only, in
            plan order.
        registry: The digest of the capability registry planning checked
            (its canonical JSON; the bound environment is not part of it).
    """

    plan: experiments.Plan | None
    recommendations: tuple[scmle.pipeline.recommendations.Recommendation, ...]
    extensions: tuple[capabilities.Coordinate, ...]
    registry: str

    @classmethod
    def make(
        cls,
        plan: experiments.Plan | None,
        advice: tuple[scmle.pipeline.recommendations.Recommendation, ...],
        registry: capabilities.Registry,
        extensions: tuple[capabilities.Coordinate, ...],
    ) -> Self:
        """Makes the blueprint of a plan checked against a registry.

        Args:
            plan: The execution plan.
            advice: The recommendations.
            registry: The capabilities, with planning's extensions.
            extensions: The keys planning registered as extension-only.

        Returns:
            The blueprint, naming the registry by its digest.
        """
        return cls(
            plan=plan,
            recommendations=advice,
            extensions=extensions,
            registry=cls.fingerprint(registry),
        )

    def settle(self, registry: capabilities.Registry) -> str | None:
        """Registers the extensions, then checks the registry is planning's.

        Args:
            registry: The run's capabilities; changed in place.

        Returns:
            Why the registry differs from the one the plan was checked
            against, or None when it is the same.
        """
        for key in self.extensions:
            if registry.records.get(key) is None:
                registry.register(roster.Roster.describe(key))
        found = self.fingerprint(registry)
        if found != self.registry:
            return (
                f"the capability registry (digest {found[:12]}) differs "
                f"from the one the plan was checked against "
                f"({self.registry[:12]}); run planning again"
            )
        return None

    def apply(self, board: object) -> None:
        """Adds the extensions to the run's capabilities and holds the plan.

        Args:
            board: The run's board.

        Raises:
            KindError: If `board` is not a run's board.
            ConfigError: If the run's capability registry is not the one
                the plan was checked against (a resume with another one).
        """
        if not isinstance(board, engine.Board):
            raise errors.KindError("a blueprint applies to a run's board")
        reason = self.settle(board.services.capabilities)
        if reason is not None:
            raise errors.ConfigError(reason)
        # Named: a slotted dataclass breaks zero-argument super() before 3.14.
        super(Blueprint, self).apply(board)

    def record(self) -> object:
        """The JSON form `rebuild` makes the blueprint again from.

        Returns:
            The plan, the recommendations, the extension keys and the
            registry digest, as their records write them.
        """
        return {
            "plan": None if self.plan is None else self.plan.encode(),
            "recommendations": [r.encode() for r in self.recommendations],
            "extensions": [key.encode() for key in self.extensions],
            "registry": self.registry,
        }

    @classmethod
    def rebuild(cls, record: object) -> Self | None:
        """Makes the blueprint again from its `record`, unpickling nothing.

        Args:
            record: What `record` returned, parsed from JSON.

        Returns:
            The blueprint, or None when `record` is not one.
        """
        if not isinstance(record, dict):
            return None
        plan = record["plan"]
        return cls(
            plan=None if plan is None else experiments.Plan.decode(plan),
            recommendations=tuple(
                scmle.pipeline.recommendations.Recommendation(
                    topic=str(r["topic"]),
                    message=str(r["message"]),
                    setting=str(r["setting"]),
                )
                for r in record["recommendations"]
            ),
            extensions=tuple(cls.locate(key) for key in record["extensions"]),
            registry=str(record["registry"]),
        )

    @staticmethod
    def fingerprint(registry: capabilities.Registry) -> str:
        """The digest of a capability registry, its bound environment left out.

        Args:
            registry: The capabilities.

        Returns:
            The hex SHA-256 digest of its canonical JSON.
        """
        return products.Canon.checksum(registry.canonize().encode("utf-8"))

    @staticmethod
    def locate(record: dict[str, str]) -> capabilities.Coordinate:
        """Parses a capability key from the JSON its `encode` writes.

        Args:
            record: The key's fields, by name.

        Returns:
            The key.

        Raises:
            KeyError: If a field is missing.
            ValueError: If a field is not one of its axis's values.
        """
        return capabilities.Coordinate(
            modality=capabilities.Modality(record["modality"]),
            task=tasks.Task(record["task"]),
            family=str(record["family"]),
            evaluation=capabilities.Evaluation(record["evaluation"]),
            uncertainty=capabilities.Uncertainty(record["uncertainty"]),
            fairness=capabilities.Fairness(record["fairness"]),
            explainability=capabilities.Explainability(
                record["explainability"]
            ),
            inference=capabilities.Inference(record["inference"]),
        )


class Planning(interface.Stage):
    """Builds the experiment plan from the development-set profile."""

    requires: ClassVar[tuple[type, ...]] = (profiling.Profiling,)
    makes: ClassVar[type[products.Product] | None] = Blueprint
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.PLANNING
    )

    def describe(
        self,
        board: engine.Board,  # noqa: ARG002 -- Stage.describe
    ) -> str:
        """Names the stage.

        Args:
            board: The run's board; not consulted.

        Returns:
            The text "build execution plan".
        """
        return "build execution plan"

    def execute(self, board: engine.Board) -> Blueprint:
        """Builds the execution plan and the recommendations.

        First records the runtime resources the capability gate plans
        against. Writes the execution plan, the capability registry, the
        decision log and the recommendations, and emits a
        `plan.recommendations` event. A candidate without an accepted
        capability declaration stops the run (`Planning.devise` raises
        `UnsupportedError`).

        Args:
            board: The run's board, holding the profile, task and manifest.

        Returns:
            The blueprint: the plan, the advice, the keys planning added
            to the capabilities and the digest of the registry it checked.
        """
        self.observe(board)
        registry = board.services.capabilities
        before = set(registry.records)
        plan = self.devise(board)
        extensions = tuple(key for key in registry.records if key not in before)
        logger.info(
            "plan devised: %d candidate(s), %d extension-only key(s)",
            len(plan.candidates),
            len(extensions),
        )
        board.journal.write("execution_plan.json", plan.encode())
        board.journal.write("capability_registry.json", registry.encode())
        board.journal.write(
            "diagnostics/decision_log.json",
            {"plan": [d.encode() for d in plan.decisions], "outcomes": []},
        )
        advice = scmle.pipeline.recommendations.Advisor.recommend(
            board.get(profiling.Partition).profile, board.services.spec
        )
        board.journal.write(
            "diagnostics/recommendations.json",
            [item.encode() for item in advice],
        )
        board.journal.emit(
            "plan.recommendations",
            f"{len(advice)} recommendation(s) for the user",
            ("diagnostics/recommendations.json",),
        )
        return Blueprint.make(plan, advice, registry, extensions)

    def observe(self, board: engine.Board) -> None:
        """Persists the runtime facts immediately before capability planning.

        Args:
            board: The run's board, whose services hold the facts.

        Raises:
            ScmleError: If the services carry no resource observation.
        """
        observation = products.Product.require(
            board.services.observation, "capability_observation"
        )
        path = "evidence/capability_resources.json"
        board.journal.write(path, observation.encode())
        board.journal.emit(
            "capability.environment.observed",
            "runtime facts captured for the capability gate",
            (path,),
            observation.encode()["environment"],
        )

    def devise(
        self,
        board: engine.Board,
    ) -> experiments.Plan:
        """Creates and validates the experiment plan from a profiled board.

        The planner remains responsible for adapter compatibility and search
        policy. The capability registry is the separate release boundary: every
        candidate in the resulting plan must have a supported capability
        declaration (an experimental one only if the candidate is listed in
        `models.experimental`) before the execution plan can reach
        ``Training``. Candidates of the `custom` and `test` families without one
        are registered as extension-only instead.

        Args:
            board: The run's board, holding the profile, task and manifest.

        Returns:
            The validated experiment plan.

        Raises:
            capabilities.UnsupportedError: If a planned candidate has no
                accepted capability declaration, or the requested fairness
                mitigation is not implemented for the task.
        """
        approved = board.services.plan
        planner = scmle.pipeline.planner.Planner(
            board.services.registry, board.services.catalog
        )
        partition = board.get(profiling.Partition)
        plan = planner.plan(
            scmle.pipeline.rules.Situation(
                spec=board.services.spec,
                profile=partition.profile,
                task=partition.task,
                models=approved.candidates if approved is not None else None,
                history=board.services.history,
                cost=board.get(ingestion.Intake).kind.cost,
            )
        )
        task = partition.task
        manifest = board.get(ingestion.Intake).manifest
        for name in plan.candidates:
            adapter = board.services.registry.get(name)
            family = adapter.boundary or adapter.family
            key = self.requisition(board, task, family)
            statuses = (
                {
                    capabilities.Status.SUPPORTED,
                    capabilities.Status.EXPERIMENTAL,
                }
                if name in board.services.spec.models.experimental
                else None
            )
            try:
                board.services.capabilities.require(
                    key,
                    statuses=statuses,
                    rows=manifest.rows,
                )
            except capabilities.UnsupportedError as error:
                if family not in {"custom", "test"}:
                    raise
                logger.warning(
                    "%s family %s accepted as extension-only: %s",
                    key,
                    family,
                    error,
                )
                if board.services.capabilities.records.get(key) is None:
                    board.services.capabilities.register(
                        roster.Roster.describe(key)
                    )
                board.services.capabilities.require(
                    key,
                    statuses={capabilities.Status.EXTENSION_ONLY},
                    rows=manifest.rows,
                )
        return plan

    def requisition(
        self,
        board: engine.Board,
        task: tasks.Task,
        family: str,
    ) -> capabilities.Coordinate:
        """Builds the complete capability request for a planned candidate.

        The key always requests library inference with no predictive
        uncertainty and no explainability output, evaluated as the tabular
        beta evaluates the task. Fairness is `mitigation` unless the
        specification requests none.

        Args:
            board: The run's board, supplying the manifest and specification.
            task: The resolved task.
            family: Family of the candidate model.

        Returns:
            The capability key requested for the candidate.

        Raises:
            capabilities.UnsupportedError: If the dataset modality is
                unknown, or group-threshold mitigation is requested for a task
                other than binary.
            ConfigError: If the manifest's modality differs from the data
                spec's.
        """
        manifest = board.get(ingestion.Intake).manifest
        if manifest.modality not in {m.value for m in capabilities.Modality}:
            raise capabilities.UnsupportedError(
                "unsupported dataset modality before training",
                {
                    "status": "unsupported",
                    "reason": "dataset manifest has an unknown modality",
                    "modality": manifest.modality,
                },
            )
        modality = capabilities.Modality(manifest.modality)
        if manifest.modality != board.services.spec.data.modality:
            raise errors.ConfigError(
                "dataset manifest modality does not match the project data "
                f"spec: {manifest.modality!r} != "
                f"{board.services.spec.data.modality!r}"
            )
        fairness = (
            capabilities.Fairness.NONE
            if board.services.spec.fairness.mitigation == "none"
            else capabilities.Fairness.MITIGATION
        )
        key = capabilities.Coordinate(
            modality=modality,
            task=task,
            family=family,
            evaluation=kinds.TABULAR_BETA_EVALUATIONS[task],
            uncertainty=capabilities.Uncertainty.NONE,
            fairness=fairness,
            explainability=capabilities.Explainability.NONE,
            inference=capabilities.Inference.LIBRARY,
        )
        if (
            board.services.spec.fairness.mitigation == "group_thresholds"
            and task is not tasks.Task.BINARY
        ):
            board.services.capabilities.refuse(
                key,
                "group-threshold mitigation is implemented for binary tasks "
                "only; reweighing mitigates multiclass and regression tasks",
            )
        return key
