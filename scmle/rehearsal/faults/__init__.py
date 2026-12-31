"""Local scenarios for the fault catalogue.

Each scenario starts the real local service (the generated ``serve.py`` in a
subprocess, as ``scmle.rehearsal.demo`` does), the local object-store and
metrics emulators, a real ledger or a real workflow executor, breaks it the
way the fault says and measures recovery with a monotonic clock. Everything
the scenarios start is owned by a `Fleet`, which stops it in ``close`` and
counts anything still alive afterwards.

These are local processes and emulators. The control plane in `Restore`
runs revisions as processes. None of this is a cloud, a container
orchestrator, a network partition or a machine crash; the catalogue
(`scmle.operations.recovery`) says so per fault.

The package splits the scenarios by what breaks: `harness` (the fleet, the
service, its probes and the `Scenario` base, whose `registry` maps each
fault id to its scenario class and whose `rehearse` runs them), `crashes`
(killed processes, jobs and ledgers), `service` (refused bundles, keys and
schemas, and a rolling restart), `outages` (the object store and the
metrics sink) and `release` (a bad release on a process control plane).
Importing the package defines, and so registers, every scenario.
"""

import logging
from scmle.rehearsal.faults.crashes import Continuity
from scmle.rehearsal.faults.crashes import Interruption
from scmle.rehearsal.faults.crashes import JOB_CHILD
from scmle.rehearsal.faults.crashes import Kill
from scmle.rehearsal.faults.crashes import KILLED_RETURN_CODE
from scmle.rehearsal.faults.crashes import LEDGER_WRITER
from scmle.rehearsal.faults.crashes import STATE_WRITER
from scmle.rehearsal.faults.harness import ENVIRONMENT
from scmle.rehearsal.faults.harness import Fleet
from scmle.rehearsal.faults.harness import Folder
from scmle.rehearsal.faults.harness import FULL_TRAFFIC_PERCENT
from scmle.rehearsal.faults.harness import GOLDEN
from scmle.rehearsal.faults.harness import Golden
from scmle.rehearsal.faults.harness import Instance
from scmle.rehearsal.faults.harness import INTERRUPTED_STEP_RUNS
from scmle.rehearsal.faults.harness import LABEL_NOISE_RATE
from scmle.rehearsal.faults.harness import METHOD_CLOCK
from scmle.rehearsal.faults.harness import MODEL
from scmle.rehearsal.faults.harness import READY_SECONDS
from scmle.rehearsal.faults.harness import ROTATED_KEY
from scmle.rehearsal.faults.harness import Scenario
from scmle.rehearsal.faults.harness import SPOOLED_SAMPLES
from scmle.rehearsal.faults.harness import Stage
from scmle.rehearsal.faults.harness import Verdict
from scmle.rehearsal.faults.harness import WRONG_KEY
from scmle.rehearsal.faults.outages import Blackout
from scmle.rehearsal.faults.outages import Disconnect
from scmle.rehearsal.faults.release import Processes
from scmle.rehearsal.faults.release import Restore
from scmle.rehearsal.faults.release import Rig
from scmle.rehearsal.faults.service import Client
from scmle.rehearsal.faults.service import DRAIN_REQUESTS
from scmle.rehearsal.faults.service import DRAIN_SECONDS
from scmle.rehearsal.faults.service import Impersonation
from scmle.rehearsal.faults.service import Reshape
from scmle.rehearsal.faults.service import Restart
from scmle.rehearsal.faults.service import Rotation
from scmle.rehearsal.faults.service import Tampering

logger = logging.getLogger(__name__)

__all__ = [
    "DRAIN_REQUESTS",
    "DRAIN_SECONDS",
    "ENVIRONMENT",
    "FULL_TRAFFIC_PERCENT",
    "GOLDEN",
    "INTERRUPTED_STEP_RUNS",
    "JOB_CHILD",
    "KILLED_RETURN_CODE",
    "LABEL_NOISE_RATE",
    "LEDGER_WRITER",
    "METHOD_CLOCK",
    "MODEL",
    "READY_SECONDS",
    "ROTATED_KEY",
    "SPOOLED_SAMPLES",
    "STATE_WRITER",
    "WRONG_KEY",
    "Blackout",
    "Client",
    "Continuity",
    "Disconnect",
    "Fleet",
    "Folder",
    "Golden",
    "Impersonation",
    "Instance",
    "Interruption",
    "Kill",
    "Processes",
    "Reshape",
    "Restart",
    "Restore",
    "Rig",
    "Rotation",
    "Scenario",
    "Stage",
    "Tampering",
    "Verdict",
]
