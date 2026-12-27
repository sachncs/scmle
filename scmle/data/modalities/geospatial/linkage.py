"""Caller-owned predicates and transformers applied to features."""

from collections.abc import Sequence
import dataclasses
import logging

import numpy

from scmle.data.modalities.geospatial.evidence import Match
from scmle.data.modalities.geospatial.geometry import Placemark
from scmle.data.modalities.geospatial.geometry import Predicate
from scmle.data.modalities.geospatial.geometry import Transformer
from scmle.data.modalities.geospatial.identity import GeometryError

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Matcher:
    """A caller-owned spatial join predicate and its stable name.

    Attributes:
        predicate: The predicate on a left and a right feature.
        name: Stable name and version of the predicate, recorded in errors.
    """

    predicate: Predicate
    name: str

    def probe(self, left: Placemark, right: Placemark) -> bool | numpy.bool_:
        """Runs the predicate on one pair of features.

        Args:
            left: The left feature.
            right: The right feature.

        Returns:
            The predicate's boolean result.

        Raises:
            GeometryError: If the predicate raises or returns a value that is
                not a boolean.
        """
        try:
            result = self.predicate(left, right)
        except Exception as error:
            raise GeometryError(
                "caller-owned spatial join predicate failed",
                {
                    "code": "predicate_failure",
                    "predicate_name": self.name,
                    "exception": type(error).__name__,
                },
            ) from error
        if not isinstance(result, (bool, numpy.bool_)):
            logger.debug(
                "spatial join predicate %s returned a %s",
                self.name,
                type(result).__name__,
            )
            raise GeometryError(
                "spatial join predicate must return a boolean",
                {
                    "code": "invalid_predicate_result",
                    "predicate_name": self.name,
                    "result_type": type(result).__name__,
                },
            )
        return result

    def pairs(
        self,
        left: Sequence[Placemark],
        right: Sequence[Placemark],
        limit: int,
    ) -> list[Match]:
        """Applies the predicate to every left and right pair of features.

        Args:
            left: Features of the left dataset.
            right: Features of the right dataset.
            limit: Maximum matches retained.

        Returns:
            The matching pairs, in comparison order.

        Raises:
            GeometryError: If the predicate raises or returns a non-boolean,
                or the matches exceed ``limit``.
        """
        matches: list[Match] = []
        for first in left:
            for second in right:
                if not bool(self.probe(first, second)):
                    continue
                matches.append(
                    Match(left=first.identifier, right=second.identifier)
                )
                if len(matches) > limit:
                    logger.debug(
                        "spatial join %s exceeds the match limit %d",
                        self.name,
                        limit,
                    )
                    raise GeometryError(
                        "spatial join exceeds the match limit; provide a "
                        "bounded output policy",
                        {
                            "code": "match_limit_exceeded",
                            "match_limit": limit,
                        },
                    )
        logger.debug(
            "spatial join %s matched %d pairs", self.name, len(matches)
        )
        return matches


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Projection:
    """A caller-owned coordinate transformer between two CRS.

    Attributes:
        transformer: The coordinate transformation.
        source: CRS of the features.
        target: CRS to transform them to.
        name: Stable name and version of the transformer.
    """

    transformer: Transformer
    source: str
    target: str
    name: str

    def apply(self, feature: Placemark) -> Placemark:
        """Transforms one feature and checks its metadata is unchanged.

        Args:
            feature: The feature to transform.

        Returns:
            The transformed feature.

        Raises:
            GeometryError: If the transformer raises, returns a non-feature,
                or changes the feature's ID, properties, label, or
                observation time.
        """
        try:
            transformed = self.transformer(feature, self.source, self.target)
        except Exception as error:
            raise GeometryError(
                "caller-owned coordinate transformer failed",
                {
                    "code": "transformer_failure",
                    "transformer_name": self.name,
                    "exception": type(error).__name__,
                },
            ) from error
        if not isinstance(transformed, Placemark):
            logger.debug(
                "coordinate transformer %s returned a non-feature", self.name
            )
            raise GeometryError(
                "coordinate transformer must return a Placemark",
                {
                    "code": "invalid_transformer_result",
                    "transformer_name": self.name,
                },
            )
        if (
            transformed.identifier != feature.identifier
            or dict(transformed.properties) != dict(feature.properties)
            or transformed.label != feature.label
            or transformed.time != feature.time
        ):
            logger.debug(
                "coordinate transformer %s changed feature metadata",
                self.name,
            )
            raise GeometryError(
                "coordinate transformation changed feature metadata",
                {
                    "code": "transformer_metadata_changed",
                    "feature_id": feature.identifier,
                },
            )
        return transformed

    def transform(self, features: Sequence[Placemark]) -> tuple[Placemark, ...]:
        """Applies the transformer to every feature.

        Args:
            features: The features to transform.

        Returns:
            The transformed features, in order.

        Raises:
            GeometryError: If the transformer raises, returns a non-feature,
                or changes a feature's ID, properties, label, or observation
                time.
        """
        transformed = tuple(self.apply(feature) for feature in features)
        logger.info(
            "transformed %d features from %s to %s with %s",
            len(transformed),
            self.source,
            self.target,
            self.name,
        )
        return transformed
