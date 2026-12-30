"""Whether the loop's L1 alarm may trigger a retrain, from its certificate.

`Preregistration.retrain` asks for an L1 alarm to retrain. It is honoured
only when `loop_certificates.json` holds, for the alarm's false-alarm gate
(H1) and its detection-delay gate (H2), a certificate measured on the
current alarm code (`method_hash`) that passed, and the charter inputs it
was measured under are the loop's own reference risk, tolerance and alarm
level. Otherwise the alarm escalates for investigation, with the reason,
and nothing is retrained.
"""

import dataclasses
import logging
from pathlib import Path

from scmle.assurance.detectors import hashing
import scmle.certificates
from scmle.governance.loop import terms
from scmle.monitoring import sequential_tests

logger = logging.getLogger(__name__)

STORE = "loop_certificates.json"
GATES = ("H1", "H2")
SETTINGS = {
    "reference_risk": "reference",
    "tolerance": "tolerance",
    "alpha_alarm": "alarm",
}
"""Charter input in the store to the `Preregistration` field it must equal."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Retraining:
    """Whether an L1 alarm under one policy may retrain.

    Attributes:
        policy: The loop's pre-registered policy.
        directory: Folder of the certificate stores; the shipped stores when
            None.
    """

    policy: terms.Preregistration
    directory: Path | None = None

    @staticmethod
    def fingerprint() -> str:
        """Hashes the alarm code gates H1 and H2 measured.

        The harness must store this as each gate's `method_hash`.

        Returns:
            The code hash of `sequential_tests.Mixture`.
        """
        return hashing.Code(objects=(sequential_tests.Mixture,)).digest()

    def examine(self) -> scmle.certificates.Warrant:
        """Whether an L1 alarm under the policy may retrain.

        Returns:
            `gating` when gates H1 and H2 are current and passed and were
            measured under the policy's settings; otherwise `descriptive`.
        """
        current = self.fingerprint()
        shelf = scmle.certificates.Shelf(name=STORE, directory=self.directory)
        found = shelf.examine(dict.fromkeys(GATES, current))
        if not found.gating:
            return found
        inputs = shelf.inputs()
        for stored, field in SETTINGS.items():
            if inputs.get(stored) != getattr(self.policy, field):
                return scmle.certificates.Warrant.descriptive(
                    f"{STORE} was measured under other settings: {stored} "
                    f"{inputs.get(stored)!r}, not "
                    f"{getattr(self.policy, field)!r}"
                )
        return found

    def refusal(self) -> str:
        """Why an L1 alarm under the policy may not retrain.

        Returns:
            An empty string when `retrain` is set and `examine` is `gating`;
            otherwise the reason the alarm escalates instead.
        """
        if not self.policy.retrain:
            return "alarm is not certified"
        found = self.examine()
        if not found.gating:
            logger.info("L1 alarm may not retrain: %s", found.reason)
        return "" if found.gating else found.reason
