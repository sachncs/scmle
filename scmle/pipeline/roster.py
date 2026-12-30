"""The built-in capability registry.

Every registered kind declares its own capability records
(`kinds.Kind.declare`), and `Roster.enrol` enrols them all; the extension
declaration is here too (`Roster.describe`). The planning stage checks every
candidate against this registry.
"""

from collections.abc import Mapping
import dataclasses
import logging
import types

from scmle.contracts import capabilities
from scmle.pipeline import kinds

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Roster:
    """The data kinds whose capability records a run enrols.

    Attributes:
        registered: Every registered kind, by modality name.
    """

    registered: Mapping[str, kinds.Kind] = types.MappingProxyType(kinds.KINDS)

    def enrol(self) -> capabilities.Registry:
        """Builds the explicit capability registry of every registered kind.

        Modalities, task/model paths and contract dimensions no kind declares
        are rejected before fitting rather than being inferred from an
        adapter's existence.

        Returns:
            A registry of the records every kind in `registered` declares, each
            with its status, failure modes, evidence links and limitations.
        """
        return capabilities.Registry.seed(
            record
            for kind in self.registered.values()
            for record in kind.declare()
        )

    @staticmethod
    def describe(
        key: capabilities.Coordinate,
    ) -> capabilities.Capability:
        """Describes an explicitly supplied adapter outside the beta guarantee.

        User-registered and test adapters are allowed to exercise the
        extension boundary, but they must never inherit the supported status
        of a built-in family. The plan records this distinction before the
        adapter is fitted.

        Args:
            key: The capability key of the supplied adapter.

        Returns:
            A capability with extension-only status, no required extras and
            the limitations that the built-in guarantee does not cover it.
        """
        logger.debug("describing an extension-only adapter capability")
        return capabilities.Capability(
            key=key,
            status=capabilities.Status.EXTENSION_ONLY,
            extras=(),
            resources=capabilities.Resources(memory=1.0),
            modes=(
                "adapter conformance or dependency failure",
                "resource limits exceeded",
                "missing end-to-end lifecycle evidence",
            ),
            links=("explicit adapter registration",),
            limitations=(
                "not covered by the built-in production-beta guarantee",
                (
                    "model-specific evaluation and recovery evidence is "
                    "caller-owned"
                ),
            ),
        )
