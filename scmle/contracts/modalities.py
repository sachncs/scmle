"""Evidence contracts for modality lifecycle support decisions.

The contract separates a modality's existence from its support claim. A
modality can be catalogued while it is experimental or incomplete, but the
registry never treats an incomplete declaration as usable support.
"""

from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import enum
import json
import logging
import re
from typing import ClassVar
from typing import NoReturn

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)


class Modality(enum.StrEnum):
    """Dataset modality named by a lifecycle support declaration."""

    TABULAR = "tabular"
    TEXT = "text"
    DOCUMENT = "document"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    GRAPH = "graph"
    GEOSPATIAL = "geospatial"
    RASTER = "raster"


@dataclasses.dataclass(frozen=True, slots=True, order=True)
class Bespoke:
    """Stable identity for a caller-defined dataset family.

    Extension identities let a dataset family enter the same lifecycle
    contract without pretending that the core package understands its raw
    representation. A `Declaration` for one must use the
    extension-only status, so it can never be declared as supported.
    """

    name: str

    def __post_init__(self) -> None:
        """Validates a stable, non-built-in dataset-family name.

        Raises:
            TypeError: If the name is not a string.
            ValueError: If the name is not at least two characters of
                lowercase letters, digits, ``.``, ``/`` and ``-`` that start
                and end with a letter or digit (for example
                ``acme/point-cloud``), or equals a built-in modality value.
        """
        if not isinstance(self.name, str):
            logger.debug("extension modality name must be a string")
            raise errors.KindError("extension modality name must be a string")
        if not re.fullmatch(r"[a-z0-9][a-z0-9./-]*[a-z0-9]", self.name):
            logger.debug("extension modality name is not lowercase namespaced")
            raise errors.InputError(
                "extension modality name must use lowercase namespaced "
                "characters such as 'acme/point-cloud'"
            )
        if self.name in {item.value for item in Modality}:
            logger.debug("extension modality name conflicts with a built-in")
            raise errors.InputError(
                "extension modality name conflicts with a built-in"
            )

    @property
    def value(self) -> str:
        """The serialized identity used in evidence artifacts."""
        return f"extension:{self.name}"

    @staticmethod
    def serialise(modality: "Modality | Bespoke") -> str:
        """Returns the stable serialized value for a modality identity.

        Args:
            modality: A built-in or extension modality.

        Returns:
            The built-in modality's value, or ``extension:`` followed by the
            extension name.

        Raises:
            KindError: If `modality` is not a `Modality` or `Bespoke`.
        """
        if not isinstance(modality, (Modality, Bespoke)):
            logger.debug("modality is not a Modality or Bespoke")
            raise errors.KindError("modality must be Modality or Bespoke")
        return modality.value

    @classmethod
    def restore(cls, value: str) -> "Modality | Bespoke":
        """Restores a built-in or extension modality from evidence text.

        Args:
            value: The serialized value, as returned by `serialise`.

        Returns:
            The matching built-in or extension modality.

        Raises:
            InputError: If the value is not a non-empty string, is neither a
                built-in value nor prefixed with ``extension:``, or the text
                after the prefix is not a valid `Bespoke` name.
        """
        candidate: object = value  # callers may pass a non-string
        if not isinstance(candidate, str) or not candidate.strip():
            logger.debug("modality value is not a non-empty string")
            raise errors.InputError("modality value must be a non-empty string")
        if value in {member.value for member in Modality}:
            return Modality(value)
        prefix = "extension:"
        if not value.startswith(prefix):
            logger.debug("unknown modality value")
            raise errors.InputError(f"unknown modality value: {value}")
        return cls(value.removeprefix(prefix))


ModalityIdentity = Modality | Bespoke


class Phase(enum.StrEnum):
    """Stage that a modality must support before it is production eligible."""

    INGESTION = "ingestion"
    VALIDATION = "validation"
    PROFILING = "profiling"
    CURATION = "curation"
    SPLITTING = "splitting"
    FEATURE_PREPARATION = "feature_preparation"
    MODELLING = "modelling"
    EVALUATION = "evaluation"
    DATA_EXPLAINABILITY = "data_explainability"
    MODEL_EXPLAINABILITY = "model_explainability"
    PACKAGING = "packaging"
    INFERENCE = "inference"
    MONITORING = "monitoring"
    DOCUMENTATION = "documentation"
    RECOVERY_AND_RESOURCE_TESTS = "recovery_and_resource_tests"


REQUIRED_LIFECYCLE_STAGES = tuple(Phase)


class Status(enum.StrEnum):
    """Evidence level assigned to a modality declaration."""

    SUPPORTED = "supported"
    EXPERIMENTAL = "experimental"
    EXTENSION_ONLY = "extension-only"


@dataclasses.dataclass(frozen=True, slots=True)
class Proof:
    """Evidence record for one modality lifecycle stage.

    An empty ``links`` value is allowed while a declaration is being
    assembled. It makes the incomplete state explicit and lets the registry
    reject it instead of silently treating the stage as proven.

    Attributes:
        stage: Lifecycle stage covered by the record.
        links: Test, report, or artifact references proving the
            stage.
        evidence: JSON-native structured output produced by the stage.
        notes: Human-readable boundaries or observations for the stage.
        migrations: Version steps of the stored record; version 2 writes
            `evidence_links` as `links`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(renames={"evidence_links": "links"}),
    )

    stage: Phase
    links: tuple[str, ...] = ()
    evidence: Mapping[str, object] = dataclasses.field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates stage identity and evidence text.

        Raises:
            TypeError: If the stage is not a `Phase` or the evidence is
                not a mapping.
            ValueError: If the evidence is not JSON-native, or a link or note
                is blank.
        """
        if not isinstance(self.stage, Phase):
            logger.debug("stage must be Phase")
            raise errors.KindError("stage must be Phase")
        object.__setattr__(self, "links", tuple(self.links))
        if not isinstance(self.evidence, Mapping):
            logger.debug("evidence must be a mapping")
            raise errors.KindError("evidence must be a mapping")
        try:
            normalized = json.loads(
                json.dumps(
                    dict(self.evidence),
                    allow_nan=False,
                    sort_keys=True,
                )
            )
        except (TypeError, ValueError) as error:
            logger.debug("evidence must be JSON-native", exc_info=True)
            raise errors.InputError("evidence must be JSON-native") from error
        if not isinstance(normalized, dict):
            logger.debug("evidence must serialize to an object")
            raise errors.InputError("evidence must serialize to an object")
        object.__setattr__(self, "evidence", normalized)
        object.__setattr__(self, "notes", tuple(self.notes))
        qualification.Field("evidence_links").blanks(self.links)
        qualification.Field("notes").blanks(self.notes)

    @property
    def evidenced(self) -> bool:
        """Whether at least one supporting reference is present."""
        return bool(self.links)

    def encode(self) -> dict[str, object]:
        """Returns a stable JSON-compatible stage record."""
        return {
            "stage": self.stage.value,
            "links": list(self.links),
            "evidence": dict(self.evidence),
            "notes": list(self.notes),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Declaration:
    """Declared lifecycle support and evidence boundary for one modality.

    Attributes:
        modality: Dataset modality covered by the declaration.
        status: Support level assigned after review.
        evidence: Evidence records for lifecycle stages.
        extras: Package extras needed to use the modality.
        resources: Minimum runtime and environment assumptions.
        modes: Known failures that must be handled or reported.
        limitations: User-visible boundaries of the declaration.
        migrations: Version steps of the stored declaration. Version 2
            writes single-word keys (`evidence`, `extras`, `failures`,
            `missing`) and its stage records and resources in their
            version-2 layouts; the fields keep their names.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "stage_evidence": "evidence",
                "required_extras": "extras",
                "failure_modes": "failures",
                "missing_stages": "missing",
            },
            parts={
                "evidence": Proof.migrations[0],
                "resources": capabilities.Resources.migrations[0],
            },
        ),
    )

    modality: ModalityIdentity
    status: Status
    evidence: tuple[Proof, ...]
    extras: tuple[str, ...] = ()
    resources: capabilities.Resources = dataclasses.field(
        default_factory=capabilities.Resources
    )
    modes: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates declaration shape and supported-status evidence.

        Raises:
            TypeError: If the modality, status, resources or stage evidence has
                the wrong type.
            ValueError: If a stage appears twice, a required extra, failure
                mode or limitation is blank, no failure mode is declared, an
                extension modality does not have extension-only status, or a
                supported modality lacks evidence for a required lifecycle
                stage.
        """
        if not isinstance(self.modality, (Modality, Bespoke)):
            logger.debug("modality must be Modality or Bespoke")
            raise errors.KindError("modality must be Modality or Bespoke")
        if not isinstance(self.status, Status):
            logger.debug("status must be Status")
            raise errors.KindError("status must be Status")
        if not isinstance(self.resources, capabilities.Resources):
            logger.debug("resources must be capabilities.Resources")
            raise errors.KindError("resources must be capabilities.Resources")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "extras", tuple(self.extras))
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        if any(not isinstance(record, Proof) for record in self.evidence):
            logger.debug("stage_evidence must contain Proof records")
            raise errors.KindError("stage_evidence must contain Proof records")
        stages = [record.stage for record in self.evidence]
        if len(stages) != len(set(stages)):
            logger.debug("stage_evidence must not contain duplicate stages")
            raise errors.InputError(
                "stage_evidence must not contain duplicate stages"
            )
        qualification.Field("required_extras").blanks(self.extras)
        qualification.Field("failure_modes").blanks(self.modes)
        qualification.Field("limitations").blanks(self.limitations)
        if not self.modes:
            logger.debug("failure_modes must declare at least one value")
            raise errors.InputError(
                "failure_modes must declare at least one value"
            )
        if (
            isinstance(self.modality, Bespoke)
            and self.status is not Status.EXTENSION_ONLY
        ):
            logger.debug("extension modalities must use extension-only status")
            raise errors.InputError(
                "extension modalities must use extension-only status"
            )
        if self.status is Status.SUPPORTED and self.stages:
            missing = ", ".join(stage.value for stage in self.stages)
            logger.debug(
                "supported modalities require evidenced lifecycle stages: %s",
                missing,
            )
            raise errors.InputError(
                "supported modalities require evidenced lifecycle stages: "
                f"{missing}"
            )

    @property
    def stages(self) -> tuple[Phase, ...]:
        """The required lifecycle stages that are missing or lack evidence."""
        evidence = {record.stage: record for record in self.evidence}
        return tuple(
            stage
            for stage in REQUIRED_LIFECYCLE_STAGES
            if stage not in evidence or not evidence[stage].evidenced
        )

    @property
    def complete(self) -> bool:
        """Whether every required lifecycle stage has evidence."""
        return not self.stages

    def encode(self) -> dict[str, object]:
        """Returns a stable JSON-compatible declaration."""
        staged = {record.stage: record for record in self.evidence}
        return {
            "modality": self.modality.value,
            "status": self.status.value,
            "evidence": [
                staged[stage].encode()
                for stage in REQUIRED_LIFECYCLE_STAGES
                if stage in staged
            ],
            "extras": list(self.extras),
            "resources": self.resources.encode(),
            "failures": list(self.modes),
            "limitations": list(self.limitations),
            "complete": self.complete,
            "missing": [stage.value for stage in self.stages],
        }


class UnsupportedError(errors.ConfigError):
    """Raised when a modality cannot cross the support boundary."""

    category = "modality"


class Registry:
    """Registry that resolves complete modality support before execution.

    The registry has no implicit modality defaults. A declaration must be
    explicitly registered, complete, and status-eligible before a caller can
    use it.

    Attributes:
        records: Registered declarations keyed by modality.
    """

    def __init__(self, declarations: Iterable[Declaration] = ()) -> None:
        """Creates a registry and registers the supplied declarations.

        Args:
            declarations: Declarations registered in order with `register`,
                which rejects non-declarations and repeated modalities.
        """
        self.records: dict[ModalityIdentity, Declaration] = {}
        for declaration in declarations:
            self.register(declaration)

    def register(self, declaration: Declaration) -> None:
        """Registers a declaration without replacing an existing modality.

        Args:
            declaration: Modality lifecycle declaration.

        Raises:
            TypeError: If `declaration` is not a `Declaration`.
            errors.ConfigError: If the modality is already registered.
        """
        if not isinstance(declaration, Declaration):
            logger.debug("declaration must be Declaration")
            raise errors.KindError("declaration must be Declaration")
        if declaration.modality in self.records:
            logger.debug(
                "modality already registered: %s", declaration.modality.value
            )
            raise errors.ConfigError(
                f"modality already registered: {declaration.modality.value}"
            )
        self.records[declaration.modality] = declaration

    def find(self, modality: ModalityIdentity) -> Declaration | None:
        """Returns a declaration or ``None`` when it is unregistered.

        Args:
            modality: The modality to look up.

        Returns:
            The declaration, or None.

        Raises:
            TypeError: If `modality` is not a `Modality` or `Bespoke`.
        """
        if not isinstance(modality, (Modality, Bespoke)):
            logger.debug("modality must be Modality or Bespoke")
            raise errors.KindError("modality must be Modality or Bespoke")
        return self.records.get(modality)

    def require(
        self,
        modality: ModalityIdentity,
        statuses: Collection[Status] | None = None,
    ) -> Declaration:
        """Requires complete, status-eligible modality support.

        Incomplete declarations fail regardless of requested status. This
        prevents an explicit experimental opt-in from bypassing the lifecycle
        evidence boundary. An absent, incomplete or status-ineligible modality
        is refused with `UnsupportedError` (raised by
        `refuse`); a non-modality argument raises `TypeError`.

        Args:
            modality: Modality to resolve.
            statuses: Explicit statuses accepted by the caller. By default
                only ``supported`` is accepted.

        Returns:
            The registered complete declaration.
        """
        declaration = self.find(modality)
        accepted = (
            frozenset({Status.SUPPORTED})
            if statuses is None
            else frozenset(statuses)
        )
        if declaration is None:
            self.refuse(modality, "no declaration exists")
        if not declaration.complete:
            missing = [stage.value for stage in declaration.stages]
            self.refuse(
                modality,
                "declaration is incomplete",
                {"missing_stages": missing},
            )
        if declaration.status not in accepted:
            self.refuse(
                modality,
                f"registered as {declaration.status.value}; accepted statuses "
                f"are {sorted(status.value for status in accepted)}",
            )
        return declaration

    def catalog(self) -> tuple[Declaration, ...]:
        """Returns declarations in deterministic modality order."""
        return tuple(
            self.records[modality]
            for modality in sorted(self.records, key=lambda item: item.value)
        )

    def encode(self) -> dict[str, object]:
        """Returns a deterministic registry representation."""
        return {
            "declarations": [
                declaration.encode() for declaration in self.catalog()
            ]
        }

    def canonize(self) -> str:
        """Returns deterministic JSON suitable for evidence artifacts."""
        return json.dumps(
            self.encode(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    def refuse(
        self,
        modality: ModalityIdentity,
        reason: str,
        details: dict[str, object] | None = None,
    ) -> NoReturn:
        """Raises a structured pre-execution modality rejection.

        Args:
            modality: The modality that was refused; it must be a `Modality`
                or `Bespoke`, otherwise `TypeError` is raised.
            reason: Why it was refused.
            details: Extra facts added to the diagnostic.

        Raises:
            UnsupportedError: Always, with a diagnostic naming the
                modality, the reason and the registered modalities.
        """
        diagnostic: dict[str, object] = {
            "status": "unsupported",
            "reason": reason,
            "modality": Bespoke.serialise(modality),
            "registered_modalities": [
                item.modality.value for item in self.catalog()
            ],
        }
        if details:
            diagnostic.update(details)
        logger.debug(
            "unsupported modality before execution: %s; modality=%s",
            reason,
            modality.value,
        )
        raise UnsupportedError(
            f"unsupported modality before execution: {reason}; "
            f"modality={modality.value}",
            diagnostic,
        )
