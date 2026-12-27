"""Whether the loop's L1 alarm may trigger a retrain, from its certificate.

`Preregistration.retrain` asks for an L1 alarm to retrain. It is honoured
only when `loop_certificates.json` holds, for the alarm's false-alarm gate
(H1) and its detection-delay gate (H2), a certificate measured on the
current alarm code (`method_hash`) that passed, and the charter inputs it
was measured under are the loop's own reference risk, tolerance and alarm
level. Otherwise the alarm escalates for investigation, with the reason,
and nothing is retrained.
"""

from pathlib import Path

from scmle.assurance.detectors import hashing
import scmle.certificates
from scmle.governance.loop import terms
from scmle.monitoring import sequential_tests

STORE = "loop_certificates.json"
GATES = ("H1", "H2")
SETTINGS = {
    "reference_risk": "reference",
    "tolerance": "tolerance",
    "alpha_alarm": "alarm",
}
"""Charter input in the store to the `Preregistration` field it must equal."""


def fingerprint() -> str:
    """Hashes the alarm code gates H1 and H2 measured.

    The harness must store this as each gate's `method_hash`.

    Returns:
        The code hash of `sequential_tests.Mixture`.
    """
    return hashing.Code(objects=(sequential_tests.Mixture,)).digest()


def examine(
    policy: terms.Preregistration, directory: Path | None = None
) -> scmle.certificates.Warrant:
    """Whether an L1 alarm under `policy` may retrain.

    Args:
        policy: The loop's pre-registered policy.
        directory: Folder of the certificate stores; the shipped stores
            when None.

    Returns:
        `gating` when gates H1 and H2 are current and passed and were
        measured under the policy's settings; otherwise `descriptive`.
    """
    current = fingerprint()
    shelf = scmle.certificates.Shelf(name=STORE, directory=directory)
    found = shelf.examine(dict.fromkeys(GATES, current))
    if not found.gating:
        return found
    inputs = shelf.inputs()
    for stored, field in SETTINGS.items():
        if inputs.get(stored) != getattr(policy, field):
            return scmle.certificates.Warrant.descriptive(
                f"{STORE} was measured under other settings: {stored} "
                f"{inputs.get(stored)!r}, not {getattr(policy, field)!r}"
            )
    return found


def refusal(
    policy: terms.Preregistration, directory: Path | None = None
) -> str:
    """Why an L1 alarm under `policy` may not retrain.

    Args:
        policy: The loop's pre-registered policy.
        directory: Folder of the certificate stores; the shipped stores
            when None.

    Returns:
        An empty string when `retrain` is set and `examine` is `gating`;
        otherwise the reason the alarm escalates instead.
    """
    if not policy.retrain:
        return "alarm is not certified"
    found = examine(policy, directory)
    return "" if found.gating else found.reason
