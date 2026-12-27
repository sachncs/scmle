"""Geometry primitives: validation, identity and the GeoJSON feature.

`Geometry.read` turns a GeoJSON geometry object into the subclass of its
type, which validates, walks, masks and splits its coordinates; `Placemark`
is the validated feature. Only the first two values of a position count
in bounds and measures, so an elevation or measure never enters them
(MM-2).
"""

import abc
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
import dataclasses
from datetime import datetime
from datetime import UTC
import hashlib
import json
import logging
import math
import pathlib
from types import MappingProxyType
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SHA256_HEX_LENGTH = 64
MIN_COORDINATE_VALUES = 2
MIN_OBSERVATIONS = 3


class GeometryError(errors.DataError):
    """A vector or raster sample violates a geospatial invariant."""

    category = "geospatial_validation"


class TemporalError(GeometryError):
    """Temporal geospatial evidence is incomplete or invalid."""


class Geometry(abc.ABC):
    """A GeoJSON geometry object, read through its type.

    Each concrete subclass names one GeoJSON type in `name` and registers
    itself under it, so `read` finds the subclass without a ladder on the
    type.

    Attributes:
        mapping: The GeoJSON geometry object.
    """

    kinds: ClassVar[dict[str, type["Geometry"]]] = {}
    """The registered subclasses, by GeoJSON type name."""

    name: ClassVar[str] = ""
    """The GeoJSON type name of a concrete subclass; empty on a base."""

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a concrete subclass under its GeoJSON type name.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        if cls.name:
            Geometry.kinds[cls.name] = cls

    def __init__(self, mapping: Mapping[str, Any]) -> None:
        """Binds the geometry object without validating it.

        Args:
            mapping: The GeoJSON geometry object.
        """
        self.mapping = mapping

    @classmethod
    def read(cls, mapping: Mapping[str, Any]) -> "Geometry":
        """The geometry of a GeoJSON object, as the subclass of its type.

        Args:
            mapping: A GeoJSON geometry object.

        Returns:
            The geometry; its coordinates are not yet validated.

        Raises:
            GeometryError: If the type is not a supported GeoJSON type.
        """
        kind = mapping.get("type")
        if kind not in Geometry.kinds:
            raise GeometryError(
                "geometry type is not supported",
                {"code": "unsupported_geometry", "geometry_type": kind},
            )
        return Geometry.kinds[kind](mapping)

    @staticmethod
    def position(value: Any) -> bool:
        """Whether a coordinate array is one position (only numbers).

        Args:
            value: A list or tuple from a coordinate array.

        Returns:
            True when every item is a non-boolean int or float.
        """
        return all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        )

    @classmethod
    def flatten(cls, value: Any) -> tuple[float, ...]:
        """Validates a nested coordinate array and returns its numbers.

        Args:
            value: A list or tuple that is either a position (at least two
                finite non-boolean numbers) or a nested list or tuple of
                such arrays.

        Returns:
            Every coordinate number, as floats, flattened in document order.

        Raises:
            GeometryError: If an array is empty, a position has fewer
                than two numbers or a non-finite number, or a value is not a
                list, tuple, or number.
        """
        if isinstance(value, (list, tuple)):
            if not value:
                raise GeometryError(
                    "coordinate arrays must not be empty",
                    {"code": "empty_coordinates"},
                )
            if cls.position(value):
                numbers = tuple(float(item) for item in value)
                if len(numbers) < MIN_COORDINATE_VALUES or not all(
                    math.isfinite(item) for item in numbers
                ):
                    raise GeometryError(
                        "coordinates must contain finite x/y values",
                        {"code": "invalid_coordinates"},
                    )
                return numbers
            flattened: list[float] = []
            for item in value:
                flattened.extend(cls.flatten(item))
            return tuple(flattened)
        raise GeometryError(
            "coordinates must be nested numeric arrays",
            {"code": "invalid_coordinates"},
        )

    @staticmethod
    def planar(positions: list[Any]) -> numpy.ndarray:
        """The x and y of each position (MM-2: further values are dropped).

        Args:
            positions: GeoJSON positions.

        Returns:
            An (n, 2) float array.
        """
        return numpy.asarray(
            [position[:2] for position in positions], dtype=numpy.float64
        )

    @staticmethod
    def shoelace(ring: numpy.ndarray) -> float:
        """The signed area a closed ring encloses (the shoelace formula).

        Args:
            ring: An (n, 2) array of ring positions.

        Returns:
            The signed area; zero for fewer than three positions.
        """
        x, y = ring[:, 0], ring[:, 1]
        return (
            float(
                numpy.dot(x, numpy.roll(y, -1))
                - numpy.dot(y, numpy.roll(x, -1))
            )
            / 2
        )

    def substitute(self, axis: int, baseline: float) -> dict[str, Any]:
        """Replaces one coordinate axis while preserving geometry structure.

        The replacement is performed in the source CRS and keeps the
        geometry type, nesting, and non-masked coordinate dimensions intact.
        It is a bounded perturbation primitive for raw-geometry evidence; it
        does not validate domain-specific topology or spatial semantics.

        Args:
            axis: The coordinate index to replace, 0 for x or 1 for y.
            baseline: The finite value written to that axis of every
                position.

        Returns:
            A new geometry mapping with the same structure and the chosen
            axis of every position set to ``baseline``. Other coordinates
            are converted to floats. A coordinate array that is empty or not
            a nested list or tuple, or a geometry collection with no
            geometries, raises ``GeometryError``.

        Raises:
            ValueError: If ``axis`` is not 0 or 1 or ``baseline`` is not
                finite.
        """
        if axis not in (0, 1):
            raise errors.InputError("axis must be 0 for x or 1 for y")
        if not math.isfinite(float(baseline)):
            raise errors.InputError("baseline must be finite")
        return self.replace(axis, float(baseline))

    @abc.abstractmethod
    def leaves(self) -> tuple[float, ...]:
        """Validates the geometry and returns all coordinate numbers.

        Returns:
            Every coordinate number, as floats, flattened in document order
            (x, y, then any further dimensions of each position).

        Raises:
            GeometryError: If a geometry collection has no geometries or a
                member that is not an object, or the coordinates are
                invalid.
        """

    @abc.abstractmethod
    def replace(self, axis: int, baseline: float) -> dict[str, Any]:
        """The geometry with one axis of every position set to a value.

        Args:
            axis: The coordinate index to replace, already checked.
            baseline: The finite value to write, already checked.

        Returns:
            The new geometry mapping.
        """

    @abc.abstractmethod
    def positions(self) -> Iterator[Any]:
        """The positions of a validated geometry, in document order.

        Yields:
            Each position, a list or tuple of numbers.
        """

    @abc.abstractmethod
    def members(self) -> Iterator[tuple[bool, list[numpy.ndarray]]]:
        """The parts of a validated geometry, each a list of x/y arrays.

        Yields:
            Per part, whether its lines are polygon rings (the first the
            exterior, the rest holes) and the lines as (n, 2) arrays.
        """


class Simple(Geometry):
    """A geometry held in one `coordinates` array: any but a collection."""

    closed: ClassVar[bool] = False
    """Whether the lines of each part are polygon rings."""

    def leaves(self) -> tuple[float, ...]:
        """Validates the coordinates and returns all their numbers.

        Returns:
            Every coordinate number, as floats, in document order.
        """
        return self.flatten(self.mapping.get("coordinates"))

    def replace(self, axis: int, baseline: float) -> dict[str, Any]:
        """The geometry with one axis of every position set to a value.

        Args:
            axis: The coordinate index to replace.
            baseline: The value to write.

        Returns:
            The new geometry mapping.
        """
        return {
            **dict(self.mapping),
            "coordinates": self.overwrite(
                self.mapping.get("coordinates"), axis, baseline
            ),
        }

    @classmethod
    def overwrite(cls, value: Any, axis: int, baseline: float) -> list[Any]:
        """A coordinate array with one axis of every position replaced.

        Args:
            value: A nested coordinate array.
            axis: The coordinate index to replace.
            baseline: The value to write.

        Returns:
            The array as nested lists of floats.

        Raises:
            GeometryError: If an array is empty or not a list or tuple.
        """
        if not isinstance(value, (list, tuple)) or not value:
            raise GeometryError(
                "coordinates must be non-empty nested arrays",
                {"code": "invalid_coordinates"},
            )
        if cls.position(value):
            return [
                baseline if index == axis else float(item)
                for index, item in enumerate(value)
            ]
        return [cls.overwrite(item, axis, baseline) for item in value]

    def positions(self) -> Iterator[Any]:
        """The positions of the coordinates, in document order.

        Yields:
            Each position.
        """
        yield from self.walk(self.mapping["coordinates"])

    @classmethod
    def walk(cls, value: Any) -> Iterator[Any]:
        """The positions of a nested coordinate array.

        Args:
            value: A validated nested coordinate array.

        Yields:
            Each position, in document order.
        """
        if cls.position(value):
            yield value
            return
        for item in value:
            yield from cls.walk(item)

    def members(self) -> Iterator[tuple[bool, list[numpy.ndarray]]]:
        """The parts of the geometry, each a list of x/y arrays.

        Yields:
            Per part, whether its lines are rings and the lines.
        """
        for part in self.parts():
            yield self.closed, [self.planar(line) for line in part]

    @abc.abstractmethod
    def parts(self) -> list[Any]:
        """The coordinates as parts, each a list of lines.

        A point is a line of one position; a polygon's lines are its rings.

        Returns:
            The parts.
        """


class Point(Simple):
    """A GeoJSON Point: one part of one line of one position."""

    name = "Point"

    def parts(self) -> list[Any]:
        """The point as one part of one line.

        Returns:
            The parts.
        """
        return [[[self.mapping["coordinates"]]]]


class Points(Simple):
    """A GeoJSON MultiPoint: one part per position."""

    name = "MultiPoint"

    def parts(self) -> list[Any]:
        """One part, of one line of one position, per point.

        Returns:
            The parts.
        """
        return [[[item]] for item in self.mapping["coordinates"]]


class Line(Simple):
    """A GeoJSON LineString: one part of one line."""

    name = "LineString"

    def parts(self) -> list[Any]:
        """The line as one part.

        Returns:
            The parts.
        """
        return [[self.mapping["coordinates"]]]


class Lines(Simple):
    """A GeoJSON MultiLineString: one part per line."""

    name = "MultiLineString"

    def parts(self) -> list[Any]:
        """One part per line.

        Returns:
            The parts.
        """
        return [[line] for line in self.mapping["coordinates"]]


class Polygon(Simple):
    """A GeoJSON Polygon: one part whose lines are its rings."""

    name = "Polygon"
    closed = True

    def parts(self) -> list[Any]:
        """The polygon's rings as one part.

        Returns:
            The parts.
        """
        return [self.mapping["coordinates"]]


class Polygons(Simple):
    """A GeoJSON MultiPolygon: one part per polygon."""

    name = "MultiPolygon"
    closed = True

    def parts(self) -> list[Any]:
        """One part, its rings, per polygon.

        Returns:
            The parts.
        """
        return list(self.mapping["coordinates"])


class Collection(Geometry):
    """A GeoJSON GeometryCollection: its member geometries in turn."""

    name = "GeometryCollection"

    def geometries(self) -> list[Any]:
        """The member geometry objects, checked to be a non-empty list.

        Returns:
            The members.

        Raises:
            GeometryError: If the collection has no geometries.
        """
        geometries = self.mapping.get("geometries")
        if not isinstance(geometries, list) or not geometries:
            raise GeometryError(
                "geometry collection must contain geometries",
                {"code": "empty_geometry_collection"},
            )
        return geometries

    def leaves(self) -> tuple[float, ...]:
        """Validates every member and returns all coordinate numbers.

        Returns:
            Every coordinate number of every member, in document order.

        Raises:
            GeometryError: If a member is not an object or is invalid.
        """
        values: list[float] = []
        for nested in self.geometries():
            if not isinstance(nested, Mapping):
                raise GeometryError(
                    "geometry collection members must be objects",
                    {"code": "invalid_geometry_collection"},
                )
            values.extend(Geometry.read(nested).leaves())
        return tuple(values)

    def replace(self, axis: int, baseline: float) -> dict[str, Any]:
        """The collection with every member masked.

        Args:
            axis: The coordinate index to replace.
            baseline: The value to write.

        Returns:
            The new geometry mapping.
        """
        return {
            **dict(self.mapping),
            "geometries": [
                Geometry.read(item).replace(axis, baseline)
                for item in self.geometries()
            ],
        }

    def positions(self) -> Iterator[Any]:
        """The positions of every member, in document order.

        Yields:
            Each position.
        """
        for nested in self.mapping["geometries"]:
            yield from Geometry.read(nested).positions()

    def members(self) -> Iterator[tuple[bool, list[numpy.ndarray]]]:
        """The parts of every member, in document order.

        Yields:
            Per part, whether its lines are rings and the lines.
        """
        for nested in self.mapping["geometries"]:
            yield from Geometry.read(nested).members()


GEOMETRY_TYPES = frozenset(Geometry.kinds)
"""The GeoJSON geometry type names `Geometry.read` accepts."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Placemark:
    """Validated GeoJSON feature with stable serialized identity.

    Attributes:
        identifier: Non-empty identifier of the feature.
        geometry: GeoJSON geometry object.
        properties: JSON-native feature properties, exposed as a read-only
            mapping after validation.
        label: Optional JSON-native label of the feature.
        time: Optional observation time, normalized to a UTC
            datetime when given.
        geometry_hash: SHA-256 hex digest of the canonical geometry JSON.
        digest: SHA-256 hex digest of the canonical feature identity,
            covering ID, geometry hash, label, observation time, and
            properties.
    """

    identifier: str
    geometry: Mapping[str, Any]
    properties: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    label: str | int | float | bool | None = None
    time: datetime | str | None = None
    geometry_hash: str = dataclasses.field(init=False)
    digest: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Validates feature data and derive canonical content identities.

        Raises:
            ValueError: If ``identifier`` is empty.
            GeometryError: If the geometry is not an object or is
                invalid, if a property name is not a string, or if the
                properties and label are not JSON-native. An invalid or
                timezone-naive observation time raises
                ``TemporalError``.
        """
        if not self.identifier.strip():
            raise errors.InputError("feature_id must not be empty")
        if not isinstance(self.geometry, Mapping):
            raise GeometryError(
                "geometry must be an object", {"code": "invalid_geometry"}
            )
        self.shape.leaves()
        if self.time is not None:
            object.__setattr__(self, "time", self.timestamp(self.time))
        properties = dict(self.properties)
        if any(not isinstance(key, str) for key in properties):
            raise GeometryError(
                "feature property names must be strings",
                {"code": "invalid_property_name"},
            )
        try:
            json.dumps(
                {"label": self.label, "properties": properties},
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            raise GeometryError(
                "feature properties and label must be JSON-native",
                {"code": "invalid_feature_metadata"},
            ) from error
        object.__setattr__(self, "properties", MappingProxyType(properties))
        payload = json.dumps(
            self.geometry,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        object.__setattr__(
            self, "geometry_hash", hashlib.sha256(payload).hexdigest()
        )
        feature_payload = json.dumps(
            {
                "feature_id": self.identifier,
                "geometry_hash": self.geometry_hash,
                "label": self.label,
                "observation_time": self.time,
                "properties": properties,
            },
            default=lambda value: (
                value.isoformat() if isinstance(value, datetime) else value
            ),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        object.__setattr__(
            self, "digest", hashlib.sha256(feature_payload).hexdigest()
        )

    @property
    def kind(self) -> str:
        """The validated GeoJSON geometry type name."""
        return str(self.geometry["type"])

    @property
    def shape(self) -> Geometry:
        """The geometry, read as the `Geometry` subclass of its type."""
        return Geometry.read(self.geometry)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The x/y bounds of the geometry as (min x, min y, max x, max y).

        Only the first two values of each position count, so an elevation
        or measure in a 3-D or 4-D position never enters the bounds.
        """
        shape = self.shape
        shape.leaves()
        positions = list(shape.positions())
        xs = [float(position[0]) for position in positions]
        ys = [float(position[1]) for position in positions]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def centroid(self) -> tuple[float, float]:
        """The centre of the bounds as (x, y) in the source CRS units."""
        minimum_x, minimum_y, maximum_x, maximum_y = self.bounds
        return (minimum_x + maximum_x) / 2, (minimum_y + maximum_y) / 2

    def substituted(self, axis: int, baseline: float) -> "Placemark":
        """Returns a copy with one source-coordinate axis replaced.

        Args:
            axis: The coordinate index to replace, 0 for x or 1 for y.
            baseline: The finite value written to that axis of every
                position.

        Returns:
            A new feature with the masked geometry and the same ID,
            properties, label, and observation time.
        """
        return dataclasses.replace(
            self, geometry=self.shape.substitute(axis, baseline)
        )

    def measure(self) -> tuple[Any, ...]:
        """The geometry measures of the feature, in `tables.COLUMNS` order.

        Returns:
            Centre x and y of the x/y extent, width, height, polygon area,
            line length or ring perimeter, vertices, parts and the geometry
            type.
        """
        minimum, low, maximum, high = self.bounds
        area = length = 0.0
        vertices = parts = 0
        for closed, lines in self.shape.members():
            parts += 1
            for order, line in enumerate(lines):
                vertices += len(line)
                length += float(numpy.hypot(*numpy.diff(line, axis=0).T).sum())
                if closed:
                    surface = abs(Geometry.shoelace(line))
                    area += -surface if order else surface
        return (
            (minimum + maximum) / 2,
            (low + high) / 2,
            maximum - minimum,
            high - low,
            area,
            length,
            vertices,
            parts,
            self.kind,
        )

    @staticmethod
    def verify(name: str, value: str) -> None:
        """Checks that a value is a lowercase SHA-256 hex digest.

        Args:
            name: Field name, for the message.
            value: The text to check.

        Raises:
            ValueError: If the value is not 64 lowercase hexadecimal
                characters.
        """
        if len(value) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise errors.InputError(f"{name} must be a SHA-256 hex digest")

    @staticmethod
    def identify(source: str | pathlib.Path) -> str:
        """Returns a stable source identifier for a path or URI-like value.

        Args:
            source: A filesystem path or a URI-like string.

        Returns:
            ``"memory://"`` when the stripped value is empty, the stripped
            value unchanged when it contains ``"://"``, and otherwise the
            absolute ``file://`` URI of the user-expanded, resolved path.
        """
        value = str(source).strip()
        if not value:
            return "memory://"
        if "://" in value:
            return value
        return pathlib.Path(value).expanduser().resolve(strict=False).as_uri()

    @staticmethod
    def timestamp(value: datetime | str) -> datetime:
        """Parses and normalizes a timezone-aware observation time to UTC.

        Args:
            value: A timezone-aware datetime or an ISO 8601 string. A
                trailing ``Z`` or ``z`` is read as UTC.

        Returns:
            The observation time converted to UTC.

        Raises:
            TemporalError: If the text is not a valid ISO 8601 timestamp, if
                the value is neither a datetime nor text, or if the parsed
                time has no timezone offset.
        """
        if isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith(("Z", "z")):
                normalized = normalized[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as error:
                raise TemporalError(
                    f"invalid observation time: {value!r}",
                    {"code": "invalid_observation_time"},
                ) from error
        elif isinstance(value, datetime):
            parsed = value
        else:
            raise TemporalError(
                "observation time must be datetime or text",
                {"code": "invalid_observation_time"},
            )
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise TemporalError(
                "observation time must be timezone-aware",
                {"code": "timezone_required"},
            )
        return parsed.astimezone(UTC)

    @classmethod
    def parse(cls, document: Mapping[str, Any]) -> tuple[Self, ...]:
        """Reads the features of a GeoJSON FeatureCollection mapping.

        Feature IDs come from each feature's ``id`` member (as text),
        falling back to its index. Feature labels and observation times are
        not read.

        Args:
            document: A GeoJSON FeatureCollection.

        Returns:
            One feature per GeoJSON feature, in document order. Errors raised
            by the feature constructor propagate.

        Raises:
            GeometryError: If the root is not a FeatureCollection,
                ``features`` is not a list, or a member is not a Feature with
                object geometry and properties.
        """
        if document.get("type") != "FeatureCollection":
            raise GeometryError(
                "GeoJSON document must be a FeatureCollection",
                {"code": "unsupported_geojson_root"},
            )
        listed = document.get("features")
        if not isinstance(listed, list):
            raise GeometryError(
                "FeatureCollection features must be a list",
                {"code": "invalid_features"},
            )
        features: list[Self] = []
        for index, member in enumerate(listed):
            if (
                not isinstance(member, Mapping)
                or member.get("type") != "Feature"
            ):
                raise GeometryError(
                    "FeatureCollection members must be GeoJSON Features",
                    {"code": "invalid_feature", "index": index},
                )
            identifier = str(member.get("id", index))
            geometry = member.get("geometry")
            properties = member.get("properties", {})
            if not isinstance(geometry, Mapping) or not isinstance(
                properties, Mapping
            ):
                raise GeometryError(
                    "feature geometry and properties must be objects",
                    {"code": "invalid_feature", "index": index},
                )
            features.append(
                cls(
                    identifier=identifier,
                    geometry=geometry,
                    properties=properties,
                )
            )
        logger.debug("parsed %d GeoJSON features", len(features))
        return tuple(features)


Predicate = Callable[[Placemark, Placemark], bool]
"""A caller-owned spatial join predicate on a left and a right feature."""

Transformer = Callable[[Placemark, str, str], Placemark]
"""A caller-owned coordinate transformer: feature, source and target CRS."""
