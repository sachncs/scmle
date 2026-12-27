"""Versioned records: the one pydantic layer for every persisted record.

A record kind derives from `Record`: a frozen pydantic model that rejects
unknown keys and carries an integer `schema_version`. Loading is
`Kind.model_validate(raw)` and writing is `record.model_dump(mode="json")`;
both are pydantic's own methods. A part nested inside a record derives from
`Schema` and carries no version of its own: it is versioned by the record
that holds it.

Each kind reads exactly one layout, its `current` version. A stored record
that names another version is refused with an error that gives both
numbers; a record without a version key is read as the current version.
Older layouts are not migrated: a record written by an earlier build is
rewritten by that build's writer, not upgraded here. The record kinds that
are still dataclasses check their stored version with `Version`.

`schema_version` is the one snake_case key kept on purpose: eight record
kinds have a domain field named `version`, so one word would be ambiguous.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import pydantic

from scmle.contracts import errors

logger = logging.getLogger(__name__)

KEY = "schema_version"

Layout = dict[str, Any]


class Schema(pydantic.BaseModel):
    """Immutable pydantic base that rejects unknown fields."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


@dataclasses.dataclass(frozen=True, slots=True)
class Version:
    """The one stored version a record kind reads.

    Attributes:
        current: The version this build writes and reads.
        name: The record kind, for error messages.
    """

    current: int = 1
    name: str = "record"

    def load(self, raw: Mapping[str, Any]) -> Layout:
        """Checks a stored record's version and stamps it as current.

        Args:
            raw: The stored record.

        Returns:
            A copy of the record with `schema_version` set to `current`.

        Raises:
            InputError: If the stored version is not an integer or is not
                `current`.
        """
        layout = dict(raw)
        if KEY in layout:
            self.check(layout[KEY])
        layout[KEY] = self.current
        return layout

    def strip(self, raw: Mapping[str, Any]) -> Layout:
        """Checks a stored record's version and removes its version key.

        Args:
            raw: The stored record.

        Returns:
            A copy of the record without `schema_version`.

        Raises:
            InputError: If the stored version is not an integer or is not
                `current`.
        """
        layout = self.load(raw)
        del layout[KEY]
        return layout

    def stamp(self, layout: Mapping[str, Any]) -> Layout:
        """Returns a layout led by its version key, ready to be written.

        Args:
            layout: The record's fields.

        Returns:
            The fields with `schema_version` set to `current` first.
        """
        return {KEY: self.current, **layout}

    def check(self, value: Any) -> None:
        """Refuses a stored version other than the current one.

        Args:
            value: The stored `schema_version`.

        Raises:
            InputError: If `value` is not an integer or is not `current`.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            logger.debug("%s schema version is not an integer", self.name)
            raise errors.InputError(
                f"{self.name} schema version must be an integer"
            )
        if value != self.current:
            logger.debug(
                "%s record version %d is not %d",
                self.name,
                value,
                self.current,
            )
            raise errors.InputError(
                f"{self.name} record has schema version {value}; this build "
                f"reads only version {self.current} (rewrite it with the "
                "build that wrote it)"
            )


class Record(Schema):
    """A persisted record kind with one schema version.

    Attributes:
        schema_version: The layout version the record is stored in.
        current: The one version the kind writes and reads.
    """

    schema_version: int = pydantic.Field(default=1, ge=1)
    current: ClassVar[int] = 1

    def __init__(self, /, **data: Any) -> None:
        """Builds a record in code at the kind's current version.

        Args:
            **data: The field values; `schema_version` defaults to the
                kind's current version.
        """
        data.setdefault(KEY, type(self).current)
        super().__init__(**data)

    # pydantic calls a custom `__init__` from `model_validate` too; this
    # marks it as the base initialiser, so loading checks the stored version.
    __init__.__pydantic_base_init__ = True  # type: ignore[attr-defined]

    @pydantic.model_validator(mode="before")
    @classmethod
    def admit(cls, raw: Any) -> Any:
        """Checks a stored record's version before validation.

        Args:
            raw: The stored record, or a value pydantic will reject.

        Returns:
            The record with `schema_version` set to the current version, or
            `raw` unchanged when it is not a mapping.

        Raises:
            InputError: If the stored version is not the current one.
        """
        if not isinstance(raw, Mapping):
            return raw
        return Version(cls.current, cls.__name__).load(raw)


@dataclasses.dataclass(frozen=True)
class Spelling:
    """How a part's field names map to its stored keys, both ways.

    A group collects fields into one stored object: `{"digests":
    {"data_hash": "data"}}` stores the field `data_hash` as `digests.data`.
    A part (a mapping, or a list of mappings) is spelled by its own
    spelling.

    Attributes:
        renames: Field name to stored key; distinct fields map to distinct
            keys.
        groups: Name of a stored object to its fields and their stored keys.
        parts: Stored key of a nested part to the part's spelling.
    """

    renames: Mapping[str, str] = dataclasses.field(default_factory=dict)
    groups: Mapping[str, Mapping[str, str]] = dataclasses.field(
        default_factory=dict
    )
    parts: Mapping[str, "Spelling"] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Rejects a spelling that could not be read back and copies its maps.

        Raises:
            InputError: If two fields are spelled with the same key.
        """
        if len(set(self.renames.values())) != len(self.renames):
            logger.debug("a spelling's renames must be injective")
            raise errors.InputError("a spelling's renames must be injective")
        object.__setattr__(self, "renames", dict(self.renames))
        object.__setattr__(
            self,
            "groups",
            {name: dict(keys) for name, keys in self.groups.items()},
        )
        object.__setattr__(self, "parts", dict(self.parts))

    def write(self, layout: Layout) -> Layout:
        """Returns a layout keyed by field name in its stored keys.

        Args:
            layout: The part keyed by field name.

        Returns:
            The part in its stored layout.

        Raises:
            InputError: If a stored key or group would overwrite a key that
                is already present.
        """
        moved = self.rename(layout, self.renames)
        for key, part in self.parts.items():
            if key in moved:
                moved[key] = self.shift(moved[key], part.write)
        for name, keys in self.groups.items():
            if name in moved:
                logger.debug("gathering would overwrite a stored key")
                raise errors.InputError(
                    f"gathering would overwrite the stored key {name!r}"
                )
            moved[name] = {
                new: moved.pop(old) for old, new in keys.items() if old in moved
            }
        return moved

    def read(self, layout: Layout) -> Layout:
        """Returns a stored layout keyed by field name.

        Args:
            layout: The part in its stored layout.

        Returns:
            The part keyed by field name.

        Raises:
            InputError: If a group holds a key that names no field, or a
                field would overwrite a key that is already present.
        """
        moved = dict(layout)
        for name, keys in self.groups.items():
            group = dict(moved.pop(name, {}))
            for old, new in keys.items():
                if new in group:
                    moved[old] = group.pop(new)
            if group:
                logger.debug("a group holds %d unknown keys", len(group))
                raise errors.InputError(
                    f"{name} holds keys that name no field: {sorted(group)}"
                )
        for key, part in self.parts.items():
            if key in moved:
                moved[key] = self.shift(moved[key], part.read)
        return self.rename(
            moved, {new: old for old, new in self.renames.items()}
        )

    @staticmethod
    def shift(value: Any, move: Callable[[Layout], Layout]) -> Any:
        """Spells a nested part, or each part of a list, one way.

        Args:
            value: A mapping, a list of mappings, or anything else (unchanged).
            move: The part's spelling in one direction.

        Returns:
            The moved value.
        """
        if isinstance(value, Mapping):
            return move(dict(value))
        if isinstance(value, list | tuple):
            return [
                move(dict(item)) if isinstance(item, Mapping) else item
                for item in value
            ]
        return value

    @staticmethod
    def rename(layout: Layout, renames: Mapping[str, str]) -> Layout:
        """Renames keys of a layout.

        Args:
            layout: The layout to move.
            renames: Old key to new key.

        Returns:
            The moved layout.

        Raises:
            InputError: If a renamed key would overwrite a key that is
                already present.
        """
        clashes = {
            new
            for old, new in renames.items()
            if old in layout and new in layout
        }
        if clashes:
            logger.debug(
                "renaming would overwrite %d stored keys", len(clashes)
            )
            raise errors.InputError(
                f"renaming would overwrite stored keys: {sorted(clashes)}"
            )
        return {renames.get(key, key): value for key, value in layout.items()}


class Spelled(Schema):
    """A part or record whose stored keys differ from its field names.

    Its `spelling` maps a layout keyed by field name to the stored layout
    (one word per key, shared prefixes as objects) and back, so code keeps
    the field names while files carry the approved vocabulary. Dumping
    writes the stored layout; loading reads the stored layout, and keyword
    arguments by field name. A kind that is also a `Record` (listed before
    it in the bases) checks the stored version first.

    Attributes:
        spelling: Field-name layout to stored layout, applied at the top
            level only; nested parts carry their own.
    """

    spelling: ClassVar[Spelling] = Spelling()

    @pydantic.model_validator(mode="before")
    @classmethod
    def admit(cls, raw: Any) -> Any:
        """Moves a stored layout to the field names before validation.

        Args:
            raw: The stored record, keyword arguments, or a value pydantic
                will reject.

        Returns:
            The layout keyed by field name, or `raw` unchanged when it is not
            a mapping.

        Raises:
            InputError: If the stored version is not the current one.
        """
        if not isinstance(raw, Mapping):
            return raw
        layout = dict(raw)
        if issubclass(cls, Record):
            layout = Version(cls.current, cls.__name__).load(layout)
        if set(layout) - set(cls.model_fields):
            layout = cls.spelling.read(layout)
        return layout

    @pydantic.model_serializer(mode="wrap")
    def spell(self, handler: pydantic.SerializerFunctionWrapHandler) -> Any:
        """Writes the stored layout.

        Args:
            handler: pydantic's serializer for the fields.

        Returns:
            The dumped record with its stored keys.
        """
        dumped = handler(self)
        if not isinstance(dumped, dict):
            return dumped
        return type(self).spelling.write(dumped)
