"""Per-column attestations that a strong predictor is legitimate.

The leakage screen (`screen.vetting`) cannot tell a strong legitimate predictor
from a leak without provenance: both have a large, significant effect. In a
charter run a certified suspect is therefore quarantined, and the only way to
keep it is evidence a person is willing to put their name to. That evidence is
a `Affidavit`: the column, who states what, the evidence a third
party could check, the dates it is valid, the charter it covers and how long
before the prediction moment the value is known. It is the same record as an
as-of attestation in `provenance.py`, so the admissibility rules treat the
column exactly as they treat any attested field: it is admitted with a flag,
its tier is `attested`, never `confirmed`.

Rules, all enforced here or in `qualify.py`:

* An attestation counts only for the charter named in its `scope` and only
  on days between `date` and `expires`. Anything else is ignored, the column
  stays blocked, and the run says why.
* An attestation never changes what the screen measured. The suspect, its
  p-values and its bound stay in `leakage_suspicions` and in the ledger; the
  override is a separate ledger diagnostic (`leakage.attestation:<column>`)
  with the attester, the dates and the screen's p-value.
* An attestation about a column the screen did not flag changes nothing and
  is reported as unused.

What this is not: a proof that the column is legitimate, and not a
verification of the attester. The signature of the person is not checked; the
file is as trustworthy as the process that produced it, and the tier says
`attested`, not `confirmed`.

File format (JSON, schema version 2, the only version read)::

    {
        "schema_version": 2,
        "attestations": [
            {
                "column": "...",
                "attestor": "...",
                "role": "...",
                "statement": "...",
                "evidence": "...",
                "date": "YYYY-MM-DD",
                "expires": "YYYY-MM-DD",
                "scope": "<charter_hash>",
                "seconds": 0,
            }
        ],
    }
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.admissibility import provenance
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

WRITER = "attested legitimate predictor"
OWN_FIELDS = ("column", "seconds")
VERSION = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Affidavit:
    """A named person's statement that one column is a legitimate predictor.

    Attributes:
        column: The column the statement is about.
        attestation: The statement, its evidence, dates and scope.
        seconds: How long before the prediction moment the value is
            known (>= 0 for a value known no later than the moment).
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    column: str
    attestation: provenance.Attestation
    seconds: float

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `column` is empty or not a string, or
                `seconds` is not a finite number.
        """
        if not self.column or not isinstance(self.column, str):
            raise errors.InputError("column must be a non-empty string")
        qualification.Field(name="seconds").finite(self.seconds)

    def field(self) -> provenance.Pedigree:
        """Builds the provenance record the admissibility rules consume.

        Returns:
            A record for the column with origin `derived`, `WRITER` as its
            writer, a `lag` as-of rule of `seconds` whose source is
            `attested`, serving availability `yes`, no definition history, an
            unknown write time and overwrite status, and this attestation.
        """
        return provenance.Pedigree(
            name=self.column,
            origin=provenance.Origin.DERIVED,
            writer=WRITER,
            stamp=provenance.Stamp.UNKNOWN,
            overwritten=provenance.Overwritten.UNKNOWN,
            definitions=(),
            lead=provenance.Lead(
                kind=provenance.Cutoff.LAG, seconds=self.seconds
            ),
            provenance=provenance.Provenance.ATTESTED,
            availability=provenance.Availability.YES,
            attestation=self.attestation,
        )

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dict.

        Returns:
            A dict with `column`, `seconds` and the fields of the
            attestation.
        """
        return {
            "column": self.column,
            "seconds": self.seconds,
            **self.attestation.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record, rejecting unknown or missing fields.

        Args:
            record: A mapping with `column`, `seconds` (a finite number, not
                a bool or text) and the fields of an attestation.

        Returns:
            The record.

        Raises:
            ValueError: If `column` or `seconds` is missing, `seconds` is not
                a finite number, or the attestation fields are unexpected,
                missing or invalid.
        """
        layout = records.Version(cls.current, cls.__name__).load(record)
        del layout[records.KEY]
        body = {k: v for k, v in layout.items() if k not in OWN_FIELDS}
        own = {k: layout[k] for k in OWN_FIELDS if k in layout}
        missing = sorted(set(OWN_FIELDS) - set(own))
        if missing:
            raise errors.InputError(f"missing field(s): {missing}")
        return cls(
            column=own["column"],
            attestation=provenance.Attestation.decode(body),
            seconds=qualification.Field(name="seconds").finite(own["seconds"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple[Self, ...]:
        """Reads an attestation file.

        Args:
            path: JSON file in the format of the module docstring.

        Returns:
            The attestations, in file order.

        Raises:
            ValueError: On an unreadable file, a missing or unknown schema
                version, a malformed record or two attestations for one
                column.
        """
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.debug("cannot read an attestation file")
            raise errors.InputError(
                f"cannot read attestations {path}: {error}"
            ) from error
        if not isinstance(document, dict) or records.KEY not in document:
            raise errors.InputError(
                f"attestations must be an object with schema_version {VERSION}"
            )
        layout = records.Version(VERSION, "attestations").load(document)
        entries = layout.get("attestations")
        if not isinstance(entries, list):
            raise errors.InputError(
                "attestations must hold a list under 'attestations'"
            )
        found = tuple(cls.decode(r) for r in entries)
        names = [a.column for a in found]
        if len(set(names)) != len(names):
            raise errors.InputError("at most one attestation per column")
        logger.info("read %d attestation(s)", len(found))
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Applied:
    """What became of the attestations given to a run.

    Attributes:
        valid: Attestations in force, by column.
        rejected: Column -> why its attestation does not count.
    """

    valid: Mapping[str, Affidavit]
    rejected: Mapping[str, str]

    @classmethod
    def apply(
        cls,
        attestations: Sequence[Affidavit],
        scope: str,
        today: str,
    ) -> Self:
        """Separates the attestations that count from those that do not.

        Args:
            attestations: Everything the run was given.
            scope: The charter hash the run is bound to.
            today: ISO date on which attestations must be valid.

        Returns:
            The valid attestations and a reason for each rejected one, each
            keyed by column. An attestation is rejected when its scope is
            not `scope` or `today` falls outside its dates.

        Raises:
            ValueError: If `today` is not an ISO date.
        """
        day = provenance.Attestation.parse(today, "today")
        valid: dict[str, Affidavit] = {}
        rejected: dict[str, str] = {}
        for item in attestations:
            given = item.attestation
            if given.scope != scope:
                rejected[item.column] = (
                    f"scope {given.scope!r} is not this charter ({scope!r})"
                )
            elif not given.effective(day):
                rejected[item.column] = (
                    f"valid {given.date} to {given.expires}, not on {today}"
                )
            else:
                valid[item.column] = item
        logger.info(
            "%d attestation(s) in force, %d rejected", len(valid), len(rejected)
        )
        return cls(valid=valid, rejected=rejected)
