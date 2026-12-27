"""The immutable geospatial vector dataset and its reprojection."""

from collections.abc import Mapping
import dataclasses
import hashlib
import logging
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.data.modalities.geospatial.evidence import Join
from scmle.data.modalities.geospatial.evidence import Provenance
from scmle.data.modalities.geospatial.geometry import Placemark
from scmle.data.modalities.geospatial.geometry import Predicate
from scmle.data.modalities.geospatial.geometry import Transformer
from scmle.data.modalities.geospatial.identity import GeometryError
from scmle.data.modalities.geospatial.linkage import Matcher
from scmle.data.modalities.geospatial.linkage import Projection
from scmle.data.modalities.geospatial.splits import Splits

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dataset(Splits):
    """Immutable GeoJSON-like vector collection with CRS provenance.

    Attributes:
        features: The features of the dataset, with unique IDs.
        crs: Declared CRS, stripped of surrounding whitespace; may be empty.
        source: Canonical source identifier.
        digest: SHA-256 hex digest over the CRS and the feature
            identities, independent of feature order.
    """

    features: tuple[Placemark, ...]
    crs: str = ""
    source: str = "memory://"
    digest: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Rejects duplicate identities and derive CRS-bound content.

        Raises:
            GeometryError: If there are no features or feature
                IDs are duplicated.
            KindError: If ``crs`` is not a string.
        """
        features = tuple(self.features)
        if not features:
            raise GeometryError(
                "geospatial dataset must contain at least one feature",
                {"code": "empty_dataset"},
            )
        if not isinstance(self.crs, str):
            raise errors.KindError("crs must be a string")
        crs = self.crs.strip()
        ids = [feature.identifier for feature in features]
        if len(ids) != len(set(ids)):
            raise GeometryError(
                "geospatial dataset contains duplicate feature IDs",
                {"code": "duplicate_feature_id"},
            )
        identities = sorted(
            f"{feature.identifier}\0{feature.digest}" for feature in features
        )
        payload = f"crs:{crs}\n" + "\n".join(identities)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "crs", crs)
        object.__setattr__(self, "source", Placemark.identify(self.source))
        object.__setattr__(self, "digest", digest)

    @classmethod
    def parse(
        cls,
        document: Mapping[str, Any],
        source: str = "memory://",
        crs: str = "",
    ) -> Self:
        """Builds a dataset from a GeoJSON FeatureCollection mapping.

        Feature IDs come from each feature's ``id`` member (as text), falling
        back to its index. Feature labels and observation times are not read.
        Errors raised by the feature and dataset constructors propagate.

        Args:
            document: A GeoJSON FeatureCollection.
            source: Source identifier recorded on the dataset.
            crs: CRS identifier declared for the dataset.

        Returns:
            A dataset with one feature per GeoJSON feature.

        Raises:
            GeometryError: If the root is not a
                FeatureCollection, ``features`` is not a list, or a member is
                not a Feature with object geometry and properties.
        """
        return cls(features=Placemark.parse(document), crs=crs, source=source)

    def vet(
        self,
        other: "Dataset",
        predicate: Predicate,
        name: str,
        limit: int,
        cap: int,
    ) -> None:
        """Checks the arguments of a spatial join before any comparison.

        Args:
            other: Right-hand dataset.
            predicate: Caller-owned predicate.
            name: Stable name and version of the predicate.
            limit: Maximum Cartesian comparisons allowed.
            cap: Maximum matches retained in the evidence report.

        Raises:
            KindError: If ``other`` is not a dataset or ``predicate`` is not
                callable.
            InputError: If ``name`` is empty or a limit is not positive.
            GeometryError: If either dataset lacks a CRS or the
                CRS values differ.
        """
        if not isinstance(other, Dataset):
            raise errors.KindError("other must be a Dataset")
        if not callable(predicate):
            raise errors.KindError("predicate must be callable")
        if not name.strip():
            raise errors.InputError("predicate_name must not be empty")
        if limit < 1 or cap < 1:
            raise errors.InputError("join limits must be positive")
        if not self.crs.strip() or not other.crs.strip():
            raise GeometryError(
                "spatial joins require a declared CRS on both datasets",
                {"code": "missing_crs"},
            )
        if self.crs.strip() != other.crs.strip():
            logger.debug(
                "refusing a spatial join across CRS %s and %s",
                self.crs,
                other.crs,
            )
            raise GeometryError(
                "spatial joins require matching CRS declarations; reproject "
                "through an explicit caller-owned policy first",
                {
                    "code": "crs_mismatch",
                    "left_crs": self.crs,
                    "right_crs": other.crs,
                },
            )

    def count(self, other: "Dataset", limit: int) -> int:
        """Counts the comparisons of a spatial join, within its limit.

        Args:
            other: Right-hand dataset.
            limit: Maximum Cartesian comparisons allowed.

        Returns:
            The number of comparisons the join makes.

        Raises:
            GeometryError: If the comparisons exceed ``limit``.
        """
        comparisons = len(self.features) * len(other.features)
        if comparisons > limit:
            logger.debug(
                "refusing a spatial join of %d comparisons over the limit %d",
                comparisons,
                limit,
            )
            raise GeometryError(
                "spatial join exceeds the comparison limit; provide a "
                "bounded indexed policy",
                {
                    "code": "comparison_limit_exceeded",
                    "comparison_count": comparisons,
                    "comparison_limit": limit,
                },
            )
        return comparisons

    def join(
        self,
        other: "Dataset",
        predicate: Predicate,
        name: str,
        limit: int = 100_000,
        cap: int = 100_000,
    ) -> Join:
        """Joins two same-CRS datasets through a bounded caller predicate.

        The core package does not choose a geometry engine, infer CRS
        transformations, or silently compare coordinates in different units.
        A caller supplies a versioned predicate such as an ``intersects/v1``
        implementation. This method owns the identity checks, bounded
        execution, deterministic evidence, and fail-closed limits.

        Args:
            other: Right-hand dataset with the same declared CRS.
            predicate: Caller-owned predicate receiving one left and one right
                feature and returning a Python boolean.
            name: Stable name and version of the predicate.
            limit: Maximum Cartesian comparisons allowed.
            cap: Maximum matches retained in the evidence report.

        Returns:
            Dataset identities, counts, and matched feature IDs.

        Raises:
            KindError: If ``other`` is not a dataset or ``predicate`` is not
                callable.
            InputError: If ``name`` is empty or a limit is not positive.
            GeometryError: If either dataset lacks a CRS, the
                CRS values differ, the number of comparisons exceeds
                ``limit``, the predicate raises or returns a non-boolean, or
                the matches exceed ``cap``.
        """
        self.vet(other, predicate, name, limit, cap)
        comparisons = self.count(other, limit)
        matches = Matcher(predicate=predicate, name=name).pairs(
            self.features, other.features, cap
        )
        left = {match.left for match in matches}
        right = {match.right for match in matches}
        logger.info(
            "joined %d and %d features with %s into %d matches",
            len(self.features),
            len(other.features),
            name.strip(),
            len(matches),
        )
        return Join(
            left_dataset_hash=self.digest,
            right_dataset_hash=other.digest,
            crs=self.crs.strip(),
            predicate=name.strip(),
            left_feature_count=len(self.features),
            right_feature_count=len(other.features),
            comparisons=comparisons,
            matched=len(matches),
            unmatched_left_count=len(
                {feature.identifier for feature in self.features} - left
            ),
            unmatched_right_count=len(
                {feature.identifier for feature in other.features} - right
            ),
            limit=limit,
            match_limit=cap,
            matches=tuple(matches),
        )

    def reproject(
        self,
        target: str,
        transformer: Transformer,
        name: str,
    ) -> "Reprojection":
        """Transforms coordinates through an explicit caller-owned policy.

        The core package does not select a CRS database or geometry engine.
        The caller supplies a versioned transformer that changes geometry only;
        feature IDs, properties, labels, and observation times must remain
        stable. The returned report binds the source and target snapshots so a
        transformed dataset cannot be mistaken for the original source.

        Args:
            target: Non-empty target CRS identifier.
            transformer: Caller-owned coordinate transformation.
            name: Stable name and version of the transformer.

        Returns:
            A transformed dataset and its source/target evidence report.

        Raises:
            GeometryError: If the source CRS is missing, the
                transformer raises, returns a non-feature, or changes a
                feature's ID, properties, label, or observation time.
            InputError: If ``target`` is empty or equals the source CRS, or
                ``name`` is empty.
            KindError: If ``transformer`` is not callable.
        """
        if not self.crs.strip():
            raise GeometryError(
                "reprojection requires a declared source CRS",
                {"code": "missing_crs"},
            )
        candidate: object = target
        if not isinstance(candidate, str) or not candidate.strip():
            raise errors.InputError("target_crs must be a non-empty string")
        crs = target.strip()
        if crs == self.crs:
            raise errors.InputError(
                "target_crs must differ from the source CRS"
            )
        if not callable(transformer):
            raise errors.KindError("transformer must be callable")
        if not name.strip():
            raise errors.InputError("transformer_name must not be empty")
        features = Projection(
            transformer=transformer, source=self.crs, target=crs, name=name
        ).transform(self.features)
        dataset = Dataset(features=features, crs=crs, source=self.source)
        report = Provenance(
            source_dataset_hash=self.digest,
            target_dataset_hash=dataset.digest,
            source_crs=self.crs,
            target_crs=crs,
            transformer=name.strip(),
            features=len(features),
        )
        return Reprojection(dataset=dataset, report=report)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reprojection:
    """A transformed dataset paired with its source-bound evidence.

    Attributes:
        dataset: The transformed dataset.
        report: Evidence binding the source and transformed datasets.
    """

    dataset: Dataset
    report: Provenance

    def __post_init__(self) -> None:
        """Ensures the report describes the returned transformed dataset.

        Raises:
            InputError: If the report's target hash or CRS differs from the
                dataset's.
        """
        if self.report.target_dataset_hash != self.dataset.digest:
            raise errors.InputError(
                "reprojection report must match the transformed dataset"
            )
        if self.report.target_crs != self.dataset.crs:
            raise errors.InputError(
                "reprojection report CRS must match the dataset"
            )

    def encode(self) -> dict[str, Any]:
        """Returns the transformed identity and its reprojection evidence.

        Returns:
            A mapping with the dataset hash, CRS, and the report as a
            mapping.
        """
        return {
            "dataset_hash": self.dataset.digest,
            "crs": self.dataset.crs,
            "report": self.report.encode(),
        }
