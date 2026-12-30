"""Fault catalogue, declared objectives and the report of a recovery run.

Each `Fault` names what is broken, which stateful components it touches and
what a run on a managed platform would need. `Runner` executes the
scenarios it is given, records for each component the measured recovery
time (RTO) and the acknowledged data lost (RPO) with the method used,
compares them with the objectives declared *before* the run, and lists
every fault it did not run with the reason. A fault with no scenario is
``not_run``, never ``passed``.

Objectives are declared in `OBJECTIVES` and are not tuned to a result. A
local pass says the local service, emulators and files behaved within them
under the stated method. It says nothing about a cloud, a machine crash or
power loss, a network partition or the availability of anything.

A slow shared CI runner can start a Python service several times slower than
a workstation. ``SCMLE_RECOVERY_TIME_SCALE`` (default 1.0) multiplies the
waits of the scenarios and the RTO each objective allows; the declared
objectives are not edited, and the scale used is written into every
measurement and into the report so a scaled run is visibly not a full-speed
claim.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
import os
import time
import traceback
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

PASSED = "passed"
FAILED = "failed"
NOT_RUN = "not_run"
TIME_SCALE_ENV = "SCMLE_RECOVERY_TIME_SCALE"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scale:
    """The factor applied to scenario waits and allowed RTO.

    Attributes:
        factor: The positive factor; 1.0 is full speed.
    """

    factor: float = 1.0

    @classmethod
    def read(cls) -> "Scale":
        """The scale the environment sets (1.0 when it sets none).

        Returns:
            The positive factor read from the environment, or 1.0 if the
            variable is unset or empty.

        Raises:
            ValueError: If the environment variable is not a positive number.
        """
        text = os.environ.get(TIME_SCALE_ENV, "").strip()
        if not text:
            return cls()
        try:
            factor = float(text)
        except ValueError:
            logger.debug("refused a time scale that is not a number")
            raise errors.InputError(
                f"{TIME_SCALE_ENV} is not a number: {text!r}"
            ) from None
        if not math.isfinite(factor) or factor <= 0:
            logger.debug("refused a time scale that is not positive")
            raise errors.InputError(
                f"{TIME_SCALE_ENV} must be positive, not {text!r}"
            )
        return cls(factor=factor)

    def stretch(self, seconds: float) -> float:
        """A wait in seconds multiplied by the factor.

        Args:
            seconds: The unscaled wait.

        Returns:
            `seconds` times the factor.
        """
        return seconds * self.factor


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Objective:
    """What recovery of one stateful component must achieve.

    Attributes:
        component: Component name.
        rto_seconds: Longest tolerated time from the fault to service.
        rpo_lost: Most acknowledged units that may be lost (0 = none).
        rpo_unit: What a unit is.
        scope: What the objective covers and what it does not.
    """

    component: str
    rto_seconds: float
    rpo_lost: int
    rpo_unit: str
    scope: str


OBJECTIVES = (
    Objective(
        component="service",
        rto_seconds=30.0,
        rpo_lost=0,
        rpo_unit="requests answered differently after restart",
        scope=(
            "the serving process; stateless, so recovery is a restart to ready"
        ),
    ),
    Objective(
        component="ledger",
        rto_seconds=10.0,
        rpo_lost=0,
        rpo_unit="acknowledged ledger rows",
        scope=(
            "reload and chain verification after the writer is killed; a "
            "machine crash or power loss is not covered (no fsync is claimed)"
        ),
    ),
    Objective(
        component="registry_state",
        rto_seconds=10.0,
        rpo_lost=0,
        rpo_unit="acknowledged state writes",
        scope="atomic replacement of a state file with its writer killed",
    ),
    Objective(
        component="object_store",
        rto_seconds=30.0,
        rpo_lost=0,
        rpo_unit="acknowledged objects",
        scope=(
            "the local object-store emulator, from access restored to a "
            "verified bundle serving; not a managed object store"
        ),
    ),
    Objective(
        component="secrets",
        rto_seconds=60.0,
        rpo_lost=0,
        rpo_unit="none: secrets are held outside this system",
        scope=(
            "from detection of a credential mismatch to ready under the "
            "corrected or rotated key; a local environment variable, not a "
            "secret manager"
        ),
    ),
    Objective(
        component="telemetry_spool",
        rto_seconds=30.0,
        rpo_lost=0,
        rpo_unit="spooled samples",
        scope=(
            "from the destination returning to the spool drained; delivery is "
            "at least once, so duplicates are possible"
        ),
    ),
    Objective(
        component="job_state",
        rto_seconds=60.0,
        rpo_lost=0,
        rpo_unit="completed steps",
        scope=(
            "a workflow run killed mid-step and continued from its persisted "
            "state, including the wait for the lease to expire"
        ),
    ),
)
OBJECTIVE_OF = {item.component: item for item in OBJECTIVES}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Fault:
    """One entry of the catalogue.

    Attributes:
        id: Stable identifier.
        title: Short name.
        summary: What is broken and what recovery means.
        components: Stateful components it touches.
        local: Whether a local scenario can run it.
        caveats: What the local scenario is not.
        requirements: What a run on a managed platform needs.
    """

    id: str
    title: str
    summary: str
    components: tuple[str, ...]
    local: bool
    caveats: str
    requirements: str


CATALOGUE = (
    Fault(
        id="process_kill",
        title="Process kill",
        summary=(
            "SIGKILL the serving process; a supervisor starts a new one. Also "
            "kills a state writer at random points."
        ),
        components=("service", "registry_state"),
        local=True,
        caveats=(
            "The runner is the supervisor; no orchestrator restarts anything."
        ),
        requirements=(
            "Kill a task or revision instance and read the platform's own "
            "restart and health record."
        ),
    ),
    Fault(
        id="unhealthy_container_rolling_restart",
        title="Unhealthy instance and rolling restart",
        summary=(
            "A replacement that never becomes ready is not admitted; a ready "
            "replacement takes over without dropped requests."
        ),
        components=("service",),
        local=True,
        caveats=(
            "Processes, not containers; readiness-gated switching is done by "
            "the runner, not by a managed platform."
        ),
        requirements=(
            "A failing health check and a rolling deployment on a managed "
            "platform with the load balancer's request log."
        ),
    ),
    Fault(
        id="invalid_credentials",
        title="Invalid credentials",
        summary=(
            "The service starts with a key that does not verify its bundle; it "
            "stays alive and unready until the key is corrected."
        ),
        components=("secrets",),
        local=True,
        caveats=(
            "The credential is the bundle signing key in an environment "
            "variable; no IAM, token issuer or secret manager is involved."
        ),
        requirements=(
            "Revoked or wrong workload identity and secret versions on a "
            "managed platform."
        ),
    ),
    Fault(
        id="lost_object_store_access",
        title="Lost object-store access",
        summary=(
            "The store stops answering; the running service keeps serving; "
            "when access returns the bundle is fetched again by digest."
        ),
        components=("object_store",),
        local=True,
        caveats=(
            "A local emulator (scmle.deploy.mocks); no IAM, bucket policy, "
            "versioning or replication."
        ),
        requirements=(
            "A denied bucket policy or key on a managed object store and a "
            "restore from versioned objects."
        ),
    ),
    Fault(
        id="dependency_outage",
        title="Dependency outage",
        summary=(
            "The metrics destination is down; telemetry is spooled and drained "
            "when it returns; serving is unaffected."
        ),
        components=("telemetry_spool",),
        local=True,
        caveats="A local metrics sink; not a managed metrics backend.",
        requirements="An outage or throttling of a managed metrics backend.",
    ),
    Fault(
        id="corrupted_bundle",
        title="Corrupted bundle",
        summary=(
            "A modified model file never becomes ready; restoring the bundle "
            "from a digest-checked copy recovers."
        ),
        components=("service", "object_store"),
        local=True,
        caveats="The copy is in a local folder and an emulator.",
        requirements=(
            "A corrupted object in a managed object store and an image whose "
            "bundle digest differs from the release record."
        ),
    ),
    Fault(
        id="incompatible_schema",
        title="Incompatible schema",
        summary=(
            "Requests with a schema the service does not serve are refused "
            "with a precise status; the service keeps serving; the caller "
            "recovers by reading the schema."
        ),
        components=("service",),
        local=True,
        caveats="One local service and one client.",
        requirements=(
            "A client and a model version released on a platform that differ "
            "in schema."
        ),
    ),
    Fault(
        id="bad_release",
        title="Bad release",
        summary=(
            "A release that serves wrong answers is detected from delayed "
            "labels and rolled back to the previous revision; a release that "
            "never becomes ready is not promoted and the previous revision is "
            "restored."
        ),
        components=("service",),
        local=True,
        caveats=(
            "Revisions are local processes behind a local control plane that "
            "implements the same interface as a managed platform's control "
            "plane."
        ),
        requirements=(
            "The same on a managed platform with its real revisions and "
            "traffic shares."
        ),
    ),
    Fault(
        id="job_interruption",
        title="Job interruption with persistent state",
        summary=(
            "A workflow run is killed mid-step; after the lease expires it "
            "continues; finished steps are not repeated."
        ),
        components=("job_state",),
        local=True,
        caveats="The local executor and a local state directory.",
        requirements=(
            "Managed workflow executions with their own retry and state."
        ),
    ),
    Fault(
        id="audit_log_continuity",
        title="Audit-log continuity",
        summary=(
            "The ledger writer is killed; the chain verifies after restart and "
            "continues without a gap."
        ),
        components=("ledger",),
        local=True,
        caveats=(
            "Process kill only; no machine crash, disk full or torn page."
        ),
        requirements=(
            "The ledger on the platform's durable storage across a task "
            "replacement."
        ),
    ),
    Fault(
        id="secret_rotation_recovery",
        title="Secret rotation",
        summary=(
            "The signing key is rotated; a service with the old key cannot "
            "verify the new bundle and recovers once given the new key."
        ),
        components=("secrets",),
        local=True,
        caveats=("A rotated environment variable; no secret manager versions."),
        requirements=(
            "A rotation in a managed secret store with the workload picking up "
            "the new version."
        ),
    ),
    Fault(
        id="rollback_to_managed_revision",
        title="Rollback to a managed revision",
        summary=(
            "Traffic returns to the previous revision of the managed service "
            "and the registry follows only after the platform confirms."
        ),
        components=("service",),
        local=False,
        caveats=(
            "The registry logic is exercised in bad_release against local "
            "processes; no managed revision exists locally."
        ),
        requirements=(
            "A previous revision of a managed service with the traffic split "
            "read back from the platform."
        ),
    ),
    Fault(
        id="zone_or_region_loss",
        title="Zone or region loss",
        summary="A zone or region of the platform is unavailable.",
        components=("service", "object_store", "ledger"),
        local=False,
        caveats="Nothing local resembles it.",
        requirements="Two zones or regions and a deliberate failover.",
    ),
)
FAULT_IDS = tuple(item.id for item in CATALOGUE)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Measurement:
    """What was measured for one component in one fault.

    Attributes:
        component: Component name.
        rto: Seconds from the fault (or its detection, per
            ``method``) to the component serving again; None if it did
            not.
        lost: Acknowledged units found missing after recovery; None if
            not measured.
        method: How both were measured.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"rto_seconds": "rto", "rpo_lost": "rpo"}
    )

    component: str
    rto: float | None
    lost: int | None
    method: str

    def problems(self) -> list[str]:
        """Ways the measurement misses the declared objective.

        Compares the measurement with the objective declared for its
        component; the allowed RTO is multiplied by the time scale.

        Returns:
            One message for each way the measurement misses the declared
            objective: no recovery, a recovery time over the (scaled) objective,
            an unmeasured recovery point or too much lost; empty if it meets it.

        Raises:
            KeyError: If the component has no declared objective.
            ValueError: If the time-scale variable is set to something that
                is not a positive number.
        """
        goal = OBJECTIVE_OF[self.component]
        scale = Scale.read()
        found = []
        if self.rto is None:
            found.append(f"{self.component}: did not recover")
        elif self.rto > scale.stretch(goal.rto_seconds):
            note = (
                ""
                if scale.factor == 1.0
                else f" at time scale {scale.factor:g}"
            )
            found.append(
                f"{self.component}: RTO {self.rto:.2f}s exceeds "
                f"{scale.stretch(goal.rto_seconds):.0f}s{note}"
            )
        if self.lost is None:
            found.append(f"{self.component}: RPO not measured")
        elif self.lost > goal.rpo_lost:
            found.append(f"{self.component}: {self.lost} {goal.rpo_unit} lost")
        return found

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The component, the measured RTO (rounded to milliseconds) and
            RPO, the objective RTO, RPO and RPO unit, the time scale and the
            method as a dict.

        Raises:
            KeyError: If the component has no declared objective.
            ValueError: If the time-scale variable is set to something that
                is not a positive number.
        """
        return self.spelling.write(
            {
                "component": self.component,
                "rto_seconds": None if self.rto is None else round(self.rto, 3),
                "rto_objective_seconds": OBJECTIVE_OF[
                    self.component
                ].rto_seconds,
                "time_scale": Scale.read().factor,
                "rpo_lost": self.lost,
                "rpo_objective": OBJECTIVE_OF[self.component].rpo_lost,
                "rpo_unit": OBJECTIVE_OF[self.component].rpo_unit,
                "method": self.method,
            }
        )


@dataclasses.dataclass(slots=True, kw_only=True)
class Outcome:
    """The outcome of one fault.

    Attributes:
        fault: The catalogue id.
        status: passed, failed or not_run.
        environment: Where it ran (or why it did not).
        checks: Named boolean observations, all of which must hold.
        measurements: RTO and RPO per component.
        detail: Facts worth keeping.
        problems: Why it failed.
        seconds: Wall time of the scenario.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"fault_id": "fault"}
    )

    fault: str
    status: str = PASSED
    environment: str = ""
    checks: dict[str, bool] = dataclasses.field(default_factory=dict)
    measurements: list[Measurement] = dataclasses.field(default_factory=list)
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)
    problems: list[str] = dataclasses.field(default_factory=list)
    seconds: float = 0.0

    def judge(self) -> None:
        """Sets the problems and the status from the checks and measurements.

        The result fails if any check is false or any measurement has
        problems, and passes otherwise.
        """
        found = [f"check failed: {k}" for k, v in self.checks.items() if not v]
        for item in self.measurements:
            found.extend(item.problems())
        self.problems = found
        self.status = FAILED if found else PASSED

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The fault id, status, environment, seconds (rounded to two
            places), checks, measurements as dicts, detail and problems as a
            dict.
        """
        return self.spelling.write(
            {
                "fault_id": self.fault,
                "status": self.status,
                "environment": self.environment,
                "seconds": round(self.seconds, 2),
                "checks": dict(self.checks),
                "measurements": [m.encode() for m in self.measurements],
                "detail": self.detail,
                "problems": list(self.problems),
            }
        )


Scenario = Callable[[], Outcome]


class Runner:
    """Runs scenarios and builds the report."""

    def __init__(
        self,
        scenarios: Mapping[str, Scenario],
        catalogue: Sequence[Fault] = CATALOGUE,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Binds scenarios to the catalogue.

        Args:
            scenarios: Scenario functions by fault id.
            catalogue: The faults that exist.
            clock: Source of the monotonic time, in seconds.

        Raises:
            ValueError: If a scenario names a fault that is not in the
                catalogue or that the catalogue says cannot run locally.
        """
        known = {fault.id: fault for fault in catalogue}
        for name in scenarios:
            if name not in known:
                raise errors.InputError(f"{name} is not in the catalogue")
            if not known[name].local:
                raise errors.InputError(f"{name} cannot run locally")
        self.scenarios = dict(scenarios)
        self.catalogue = tuple(catalogue)
        self.clock = clock

    def run(self, only: Sequence[str] | None = None) -> dict[str, Any]:
        """Runs every scenario (or ``only``) and reports all faults.

        A scenario that raises an ``Exception`` (or whose result cannot be
        judged) is recorded as failed with the error and the end of its
        traceback as problems, not propagated. Each result carries the
        seconds the scenario took, by the runner's clock.

        Args:
            only: Fault ids to run; all scenarios if None. Ids that are not
                in the catalogue are ignored.

        Returns:
            The report built by `report`.
        """
        results = []
        for fault in self.catalogue:
            scenario = self.scenarios.get(fault.id)
            if scenario is None or (only is not None and fault.id not in only):
                results.append(self.skip(fault, only is not None))
                continue
            started = self.clock()
            try:
                result = scenario()
                result.judge()
            except Exception as error:  # noqa: BLE001 -- a crash is a failed fault
                # handled: recorded as crashed failed outcome
                logger.warning("the %s scenario crashed", fault.id)
                result = Outcome(
                    fault=fault.id, status=FAILED, environment="crashed"
                )
                result.problems = [
                    errors.REDACTOR.text(f"{type(error).__name__}: {error}"),
                    errors.REDACTOR.text(traceback.format_exc())[-600:],
                ]
            result.seconds = self.clock() - started
            results.append(result)
        return self.report(results)

    def skip(self, fault: Fault, selected: bool) -> Outcome:
        """Builds the not-run result of a fault.

        Args:
            fault: The fault.
            selected: Whether a subset of faults was selected for this run.

        Returns:
            A not-run result whose problem states why: not selected (a local
            fault when a subset was selected), no scenario provided (a local
            fault otherwise) or that it needs a real cloud environment (a
            fault that cannot run locally).
        """
        if fault.local and selected:
            reason = "not selected in this run"
        elif fault.local:
            reason = "no scenario was provided"
        else:
            reason = "needs a real cloud environment: " + fault.requirements
        return Outcome(
            fault=fault.id,
            status=NOT_RUN,
            environment="not run",
            problems=[reason],
        )

    def report(self, results: Sequence[Outcome]) -> dict[str, Any]:
        """Builds the report of a run from its results.

        Args:
            results: The results, normally one for each fault in the
                catalogue.

        Returns:
            A dict with the declared ``objectives``, the ``scale``, the
            catalogue as ``faults``, the ``results`` as dicts, a ``summary``
            of counts (faults, ran_locally, passed, failed, not_run) and
            ``all_local_passed``, which is true only if at least one fault
            ran and every fault that ran passed.
        """
        ran = [r for r in results if r.status != NOT_RUN]
        return {
            "objectives": [dataclasses.asdict(o) for o in OBJECTIVES],
            "time_scale": Scale.read().factor,
            "faults": [
                {
                    "id": f.id,
                    "title": f.title,
                    "summary": f.summary,
                    "components": list(f.components),
                    "local_limits": f.caveats,
                    "cloud_needs": f.requirements,
                }
                for f in self.catalogue
            ],
            "results": [r.encode() for r in results],
            "summary": {
                "faults": len(results),
                "ran_locally": len(ran),
                "passed": sum(r.status == PASSED for r in ran),
                "failed": sum(r.status == FAILED for r in ran),
                "not_run": sum(r.status == NOT_RUN for r in results),
            },
            "all_local_passed": bool(ran)
            and all(r.status == PASSED for r in ran),
        }
