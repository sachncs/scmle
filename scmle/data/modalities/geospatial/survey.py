"""Profiling and curation of a geospatial vector dataset."""

from collections.abc import Mapping
import logging
from numbers import Real
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from scmle.contracts import data
from scmle.data.modalities.curation import Curation
from scmle.data.modalities.geospatial.evidence import Profile
from scmle.data.modalities.geospatial.geometry import GeometryError
from scmle.data.modalities.geospatial.geometry import MIN_OBSERVATIONS
from scmle.data.modalities.geospatial.topology import Topology

if TYPE_CHECKING:
    from datetime import datetime

logger = logging.getLogger(__name__)


class Survey(Topology):
    """Profiling and curation of a vector dataset.

    Attributes:
        source: Canonical source identifier.
        digest: Content hash of the dataset.
    """

    __slots__ = ()

    source: str
    digest: str

    def profile(self) -> Profile:
        """Returns geometry counts, bounds, CRS, and immutable identity.

        Returns:
            A profile with the feature count, sorted geometry types, CRS,
            dataset-wide bounds, and content hash.
        """
        bounds = tuple(
            value for feature in self.features for value in feature.bounds
        )
        return Profile(
            features=len(self.features),
            geometries=tuple(
                sorted({feature.kind for feature in self.features})
            ),
            crs=self.crs,
            bounds=(
                min(bounds[0::4]),
                min(bounds[1::4]),
                max(bounds[2::4]),
                max(bounds[3::4]),
            ),
            content_hash=self.digest,
        )

    def curate(self) -> Curation:
        """Builds geometry, CRS, and spatial-interpretation evidence.

        The profile includes label counts, temporal completeness, and global
        Moran's I when a CRS is declared, at least three features exist, and
        every label is numeric; labels that do not vary report status
        ``"not_estimable"`` with the reason. Findings cover a missing CRS,
        mixed geometry types, mixed temporal state, and a mix of labeled and
        unlabeled features.

        Returns:
            A curation report for the geospatial modality.
        """
        profile_data = self.profile().encode()
        profile_data["label_counts"] = Curation.tally(
            feature.label for feature in self.features
        )
        profile_data["temporal"] = self.timeline()
        numeric_labels = [feature.label for feature in self.features]
        if not self.crs.strip():
            profile_data["spatial_autocorrelation"] = {
                "status": "blocked_missing_crs"
            }
        elif len(self.features) < MIN_OBSERVATIONS:
            profile_data["spatial_autocorrelation"] = {
                "status": "not_estimable",
                "reason": "at least three features are required",
            }
        elif any(
            isinstance(value, bool) or not isinstance(value, Real)
            for value in numeric_labels
        ):
            profile_data["spatial_autocorrelation"] = {
                "status": "not_applicable",
                "reason": "numeric values are required for every feature",
            }
        else:
            try:
                profile_data["spatial_autocorrelation"] = (
                    self.autocorrelate().encode()
                )
            except GeometryError as error:
                # MM-9: labels without variation have no statistic.
                if error.details.get("code") != "statistic_not_estimable":
                    raise
                profile_data["spatial_autocorrelation"] = {
                    "status": "not_estimable",
                    "reason": str(error),
                }
        quality_findings, risk_findings = self.findings(profile_data)
        logger.info(
            "curated %d geospatial features with %d quality and %d risk "
            "findings",
            len(self.features),
            len(quality_findings),
            len(risk_findings),
        )
        return Curation(
            modality="geospatial",
            dataset_hash=self.digest,
            samples=len(self.features),
            profile=profile_data,
            findings=quality_findings,
            risk_findings=risk_findings,
        )

    def timeline(self) -> dict[str, str | int]:
        """Summarises how completely the features carry observation times.

        Returns:
            Status ``"complete"`` with the earliest and latest observation
            time when every feature is timed, ``"mixed"`` with the timed and
            untimed counts when only some are, and ``"absent"`` when none
            is.
        """
        times = tuple(
            cast("datetime", feature.time)
            for feature in self.features
            if feature.time is not None
        )
        if times and len(times) == len(self.features):
            return {
                "status": "complete",
                "observation_time_min": min(times).isoformat(),
                "observation_time_max": max(times).isoformat(),
            }
        if times:
            return {
                "status": "mixed",
                "timed_feature_count": len(times),
                "untimed_feature_count": len(self.features) - len(times),
            }
        return {"status": "absent"}

    def findings(
        self, profile: Mapping[str, Any]
    ) -> tuple[tuple[data.Finding, ...], tuple[data.Finding, ...]]:
        """Builds the quality and risk findings of a geospatial curation.

        Args:
            profile: The curation profile, with ``temporal``,
                ``geometries`` and ``label_counts``.

        Returns:
            The quality findings (mixed temporal state, missing CRS, mixed
            geometry types) and the risk findings (mixed label state).
        """
        quality = []
        risk = []
        labels = profile["label_counts"]
        if profile["temporal"]["status"] == "mixed":
            quality.append(
                Curation.flaw(
                    "quality.geospatial-mixed-temporal-state",
                    data.Severity.WARNING,
                    {"source": self.source},
                    {"temporal": profile["temporal"]},
                    "Supply observation times for every feature or "
                    "explicitly use a non-temporal geospatial capability.",
                    blocking=False,
                )
            )
        if not self.crs.strip():
            quality.append(
                Curation.flaw(
                    "quality.geospatial-missing-crs",
                    data.Severity.ERROR,
                    {"source": self.source},
                    {"feature_count": len(self.features)},
                    "Declare the source CRS before spatial transforms or "
                    "modelling.",
                    blocking=True,
                )
            )
        if len(profile["geometries"]) > 1:
            quality.append(
                Curation.flaw(
                    "quality.geospatial-mixed-geometry",
                    data.Severity.WARNING,
                    {"source": self.source},
                    {"geometry_types": list(profile["geometries"])},
                    "Choose a geometry normalization or task-specific "
                    "handling policy.",
                    blocking=False,
                )
            )
        if "unlabeled" in labels and len(labels) > 1:
            risk.append(
                Curation.flaw(
                    "risk.geospatial-mixed-label-state",
                    data.Severity.WARNING,
                    {"source": self.source},
                    {"label_counts": labels},
                    "Declare whether unlabeled features are valid for the "
                    "intended spatial task before training.",
                    blocking=False,
                )
            )
        return tuple(quality), tuple(risk)
