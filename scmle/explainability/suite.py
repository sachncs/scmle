"""Explanation diagnostics and portable evidence construction."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import logging
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import explanations
from scmle.contracts import records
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

TOP = 10
"""Features each ranking keeps in `Attribution`. Derivation: the top-10
SHAP line of plan/research/ml_testing.md section 3.1, which H0
(`sanity.Shapley.top`) reports with intervals; the permutation ranking is
cut to the same length so the two read side by side."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attribution:
    """The SHAP (H0) and permutation top-`TOP` rankings, side by side.

    Each entry keeps the feature and its score as its source reported it:
    SHAP's mean |phi| with its bootstrap interval, permutation's mean
    metric drop with its standard deviation. A ranking whose source did
    not run, or reported nothing, is empty and says why in `reasons`.

    Attributes:
        shap: The H0 ranking (`feature`, `magnitude`, `low`, `high`).
        permutation: The permutation ranking (`feature`, `importance`,
            `std`).
        reasons: Source name (`shap` or `permutation`) to why its ranking
            is empty or cut short; absent when it is complete.
    """

    shap: tuple[Mapping[str, Any], ...] = ()
    permutation: tuple[Mapping[str, Any], ...] = ()
    reasons: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def pair(
        cls,
        shapley: Mapping[str, Any] | None,
        permutation: Mapping[str, Any] | None,
    ) -> Self:
        """Reads both rankings from their stored reports.

        Args:
            shapley: The H0 probe's encoded verdict (`shapley.json`), or
                None when it was not recorded.
            permutation: The `permutation_importance` report, or None when
                it was not run.

        Returns:
            The two rankings, each cut to `TOP` features.
        """
        reasons: dict[str, str] = {}
        shap: tuple[Mapping[str, Any], ...] = ()
        if shapley is None:
            reasons["shap"] = "the H0 probe was not recorded"
        else:
            detail = shapley.get("detail") or {}
            shap = tuple(dict(entry) for entry in detail.get("features", ()))
            shap = shap[:TOP]
            if shapley.get("status") != "pass":
                reasons["shap"] = (
                    f"{shapley.get('status')}: {shapley.get('reason', '')}"
                )
        ranked: tuple[Mapping[str, Any], ...] = ()
        if permutation is None:
            reasons["permutation"] = "permutation importance was not run"
        else:
            ranked = tuple(
                dict(entry) for entry in permutation.get("features", ())
            )[:TOP]
            if "error" in permutation or permutation.get("available") is False:
                reasons["permutation"] = str(
                    permutation.get("reason") or permutation.get("error", "")
                )
            elif permutation.get("truncated"):
                reasons["permutation"] = (
                    "truncated: the time allowance covered "
                    f"{permutation.get('features_measured')} of "
                    f"{permutation.get('features_total')} features"
                )
        logger.debug(
            "attribution rankings: %d SHAP, %d permutation",
            len(shap),
            len(ranked),
        )
        return cls(shap=shap, permutation=ranked, reasons=reasons)

    def encode(self) -> records.Layout:
        """The JSON mapping written to `diagnostics/attribution.json`.

        Returns:
            `top`, `shap`, `permutation` and `reasons`.
        """
        return {
            "top": TOP,
            "shap": [dict(entry) for entry in self.shap],
            "permutation": [dict(entry) for entry in self.permutation],
            "reasons": dict(self.reasons),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a mapping written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The rankings.
        """
        return cls(
            shap=tuple(dict(entry) for entry in layout.get("shap", ())),
            permutation=tuple(
                dict(entry) for entry in layout.get("permutation", ())
            ),
            reasons={
                str(k): str(v) for k, v in layout.get("reasons", {}).items()
            },
        )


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
