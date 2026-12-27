"""Which code each detector consists of, and what it may gate on.

A certificate is tied to a hash of the detector's source. Each detector here
is hashed over whole modules, so an edit to any helper makes its certificate
stale and the detector falls back to descriptive.
"""

import dataclasses
import logging
from types import ModuleType

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import hashing
from scmle.assurance.detectors import labels
from scmle.assurance.detectors import minhash
from scmle.assurance.detectors import missingness
from scmle.assurance.detectors import outliers
from scmle.assurance.detectors import sentinels
import scmle.data.splitting.duplicates

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Identity:
    """A detector's identity for certification and gating.

    Attributes:
        key: Key in the certificate store.
        modules: Modules whose source defines the detector.
        types: Defect types it is certified on; it may gate on a
            type only when that type's outcome passed.
    """

    key: str
    modules: tuple[ModuleType, ...]
    types: tuple[str, ...]

    def digest(self) -> str:
        """Hashes the source of the detector's modules.

        Returns:
            The code hash that a certificate for this detector must match.
        """
        return hashing.Code(objects=self.modules).digest()

    def authority(
        self, store: certificates.Store | None
    ) -> dict[str, certificates.Authority]:
        """Looks up the gating status of each defect type of the detector.

        Args:
            store: Certificates on file, or None.

        Returns:
            Defect type -> gating status for the detector's current code.
            Every status is descriptive when there is no store.
        """
        digest = self.digest()
        return {
            defect: (
                certificates.Authority.DESCRIPTIVE
                if store is None
                else store.status(self.key, digest, defect)
            )
            for defect in self.types
        }


SPECS: dict[str, Identity] = {
    spec.key: spec
    for spec in (
        Identity(key="f5-sentinel", modules=(sentinels,), types=("sentinel",)),
        Identity(
            key="f5-duplicates",
            modules=(duplicates, minhash, scmle.data.splitting.duplicates),
            types=("duplicate_exact", "duplicate_near"),
        ),
        Identity(
            key="f5-label-noise",
            modules=(labels,),
            types=("label_flip_symmetric", "label_flip_class_conditional"),
        ),
        Identity(
            key="f5-missingness",
            modules=(missingness,),
            types=("missing_mar", "missing_mnar"),
        ),
        Identity(
            key="f5-outlier-triage",
            modules=(outliers,),
            types=("outlier_error",),
        ),
    )
}

EXECUTION_ORDER = (
    "f5-sentinel",
    "f5-duplicates",
    "f5-missingness",
    "f5-label-noise",
    "f5-outlier-triage",
)
