"""Explanation diagnostics and portable evidence construction."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import logging
from typing import Any

from scmle.contracts import errors
from scmle.contracts import explanations
from scmle.evaluation import diagnostics
from scmle.explainability import dependence
from scmle.explainability import importance
from scmle.explainability import interaction

logger = logging.getLogger(__name__)

PANOPLY: tuple[diagnostics.Diagnostic, ...] = (
    importance.Importance(),
    dependence.Dependence(),
    interaction.Pairwise(),
)
"""The standard explanation diagnostics: permutation importance, partial
dependence and pairwise interaction, in that order. They hold no state, so
one shared instance of each serves every run."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Provenance:
    """The identity and interpretation fields every explanation record holds.

    All of them are explicit inputs; none is derived from an estimator or a
    diagnostic output. Any field that violates the portable explanation
    contract is rejected by `explanations.Evidence` with a
    `pydantic.ValidationError` when a record is built.

    Attributes:
        model: Explicit identity (fingerprint) of the explained model.
        bundle: Explicit digest of the model bundle.
        inputs: Explicit identity (fingerprint) of the explained input.
        snapshot: Explicit dataset identity and version.
        lineage: Explicit preprocessing graph identity.
        parameters: Resolved parameters used by the diagnostic.
        timestamp: A timezone-aware explanation creation time.
        software: Version of the producing software.
        uncertainty: Uncertainty evidence for the explanation.
        stability: Stability evidence for the explanation.
        limitations: Known limitations that travel with the result.
        caveat: Causal interpretation boundary.
        clearance: Disclosure and redaction decision.
        links: References to independently reviewable evidence.
    """

    model: str
    bundle: str
    inputs: str
    snapshot: explanations.Snapshot
    lineage: explanations.Lineage
    parameters: Mapping[str, Any]
    timestamp: datetime.datetime
    software: str
    uncertainty: Mapping[str, Any]
    stability: Mapping[str, Any]
    limitations: Sequence[str]
    caveat: str
    clearance: explanations.Clearance
    links: Sequence[explanations.Link]

    def __post_init__(self) -> None:
        """Refuses a bare string where a sequence is expected.

        Raises:
            TypeError: If `limitations` or `links` is a string.
        """
        if isinstance(self.limitations, str):
            raise errors.KindError("limitations must be a sequence of strings")
        supplied: object = self.links  # callers may pass a string
        if isinstance(supplied, str):
            raise errors.KindError(
                "evidence_links must be a sequence of Link values"
            )

    @staticmethod
    def identify(diagnostic: diagnostics.Diagnostic) -> str:
        """Returns the method name a diagnostic declares.

        Args:
            diagnostic: Explanation diagnostic that produced a result.

        Returns:
            The diagnostic's name.

        Raises:
            ValueError: If the diagnostic does not declare a usable name.
        """
        name = getattr(diagnostic, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise errors.InputError(
                "diagnostic.name must be a non-empty string"
            )
        return name

    def substantiate(
        self,
        diagnostic: diagnostics.Diagnostic,
        result: Mapping[str, Any],
    ) -> explanations.Evidence:
        """Builds deterministic explanation evidence from a diagnostic result.

        Accepts the polymorphic ``Diagnostic`` interface, so every
        explanation implementation can produce the same reviewable evidence
        record without knowing about model bundles, dataset storage, or
        feature graph implementations.

        Args:
            diagnostic: Explanation diagnostic that produced ``result``.
            result: JSON-compatible diagnostic output.

        Returns:
            A validated, portable explanation evidence record.

        Any field that violates the portable explanation contract is
        rejected with a ``pydantic.ValidationError`` raised by
        ``explanations.Evidence``.

        Raises:
            ValueError: If the diagnostic does not declare a usable name.
        """
        name = self.identify(diagnostic)
        logger.debug("building explanation evidence for %s", name)
        return explanations.Evidence(
            model_fingerprint=self.model,
            bundle_digest=self.bundle,
            input_fingerprint=self.inputs,
            snapshot=self.snapshot,
            lineage=self.lineage,
            method=explanations.Method(
                name=name,
                parameters=dict(self.parameters),
            ),
            output=dict(result),
            timestamp=self.timestamp,
            software=self.software,
            uncertainty=dict(self.uncertainty),
            stability=dict(self.stability),
            limitations=tuple(self.limitations),
            caveat=self.caveat,
            clearance=self.clearance,
            links=tuple(self.links),
        )
