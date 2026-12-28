"""Selects the kept features and registers them in the ledger.

Label-free gates (cap, as-of rule, strictness, missing rate, constant and
duplicate) decide what is kept; the kept set fixes the family size the
ledger corrects for.
"""

from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.assurance.admissibility import provenance
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

FAMILY = "synthesized"


STATISTIC = "spearman"


WRITER = "scmle.assurance.ingest.synthesize"


SECONDS = 86_400.0


class MultiplicityError(ValueError):
    """The declared family size differs from the registered hypotheses."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Selection:
    """Kept features, the manifest, and the declared family size.

    Attributes:
        frame: One column per kept feature, indexed like the targets.
        manifest: One record per proposed feature, kept or not, with the
            reason it was dropped.
        family: Number of kept features. Fixed here, before any
            feature meets the target.
        current: The one schema version the kind reads and writes.
        leads: The as-of cutoff and provenance a feature inherits from
            each tier its weakest source can prove.
    """

    current: ClassVar[int] = 2
    leads: ClassVar[
        dict[
            qualification.Tier, tuple[provenance.Cutoff, provenance.Provenance]
        ]
    ] = {
        qualification.Tier.CONFIRMED: (
            provenance.Cutoff.TIMESTAMP,
            provenance.Provenance.LOG,
        ),
        qualification.Tier.ATTESTED: (
            provenance.Cutoff.LAG,
            provenance.Provenance.ATTESTED,
        ),
    }

    frame: pandas.DataFrame
    manifest: tuple[dict[str, Any], ...]
    family: int

    @staticmethod
    def fingerprint(column: pandas.Series) -> str:
        """Digests a feature column.

        Args:
            column: The feature values.

        Returns:
            A SHA-256 hex digest, equal for identical values (NaN equals
            NaN).
        """
        values = column.to_numpy()
        if values.dtype == object:
            text = repr(list(values)).encode("utf-8")
        else:
            text = numpy.nan_to_num(
                values.astype(float), nan=-1.2345e300
            ).tobytes()
        return hashlib.sha256(text).hexdigest()

    @classmethod
    def synthesize(
        cls,
        context: evaluation.Context,
        windows: Sequence[float | None] = grammar.WINDOWS_DAYS,
        cap: int = 200,
        missing: float = 0.95,
        strict: bool = False,
    ) -> Self:
        """Builds the feature family for the cases through the as-of views.

        Args:
            context: The cases, their moment column, the related tables as
                views (keys are columns of the targets), the depth-2 routes
                and the lag between cutoff and moment.
            windows: Declared windows in days; None means all visible rows.
            cap: Cap on proposals. Proposals beyond it are dropped in
                grammar order and listed.
            missing: Features missing more often than this share are
                dropped.
            strict: Drop features whose weakest source tier is
                `unverified`.

        Returns:
            The feature set. Every dropped proposal is in the manifest with
            its reason: `cap`, `no as-of rule: <tables>`, `unverified
            (strict)`, `mostly missing`, `constant` or `duplicate of
            <name>`.

        Raises:
            InputError: If the lag is negative.
        """
        if context.lag < 0:
            logger.debug("refused a negative synthesis lag")
            raise errors.InputError("lag_days must be non-negative")
        specs = grammar.Grammar(
            sources=context.sources, nests=context.nests, windows=windows
        ).propose()
        targets = context.targets
        columns: dict[str, pandas.Series] = {}
        manifest: list[dict[str, Any]] = []
        seen: dict[str, str] = {}
        for position, spec in enumerate(specs):
            record, views, tier = spec.describe(context)
            manifest.append(record)
            if position >= cap:
                record["dropped"] = "cap"
                continue
            blocked = [
                v.name for v in views if not v.rule.readable(v.permissive)
            ]
            if blocked:
                record["dropped"] = f"no as-of rule: {blocked}"
                continue
            if strict and tier is qualification.Tier.UNVERIFIED:
                record["dropped"] = "unverified (strict)"
                continue
            values = spec.evaluate(context)
            values.index = targets.index
            values.name = spec.name
            if values.isna().mean() > missing:
                record["dropped"] = "mostly missing"
                continue
            if values.nunique(dropna=False) <= 1:  # noqa: PD101 -- counts NaN as a value and accepts an empty series, which an equality check cannot reproduce
                record["dropped"] = "constant"
                continue
            digest = cls.fingerprint(values)
            if digest in seen:
                record["dropped"] = f"duplicate of {seen[digest]}"
                continue
            seen[digest] = spec.name
            record["kept"] = True
            columns[spec.name] = values
        logger.info("kept %d of %d proposed features", len(columns), len(specs))
        return cls(
            frame=pandas.DataFrame(columns, index=targets.index),
            manifest=tuple(manifest),
            family=len(columns),
        )

    def kept(self) -> list[dict[str, Any]]:
        """Selects the manifest records of the kept features.

        Returns:
            The records whose `kept` flag is true, in manifest order.
        """
        return [m for m in self.manifest if m["kept"]]

    def encode(self) -> dict[str, Any]:
        """Serializes the set, for `feature_manifest.json`.

        Returns:
            A JSON-ready mapping with the declared family size, the number
            of proposals and the manifest.
        """
        return {
            "family": self.family,
            "proposed": len(self.manifest),
            "features": list(self.manifest),
        }

    def lineage(
        self,
        lag: float,
        views: Sequence[asof_view.View],
        today: datetime.date | None = None,
    ) -> provenance.Dictionary:
        """Builds the provenance table of the kept features.

        Each feature inherits the weakest source among the tables it reads.
        A feature whose weakest source is unverified gets an unknown as-of
        rule, so admissibility tiers it `unverified` and strict mode
        excludes it.

        Args:
            lag: Lag in days used in synthesis.
            views: Every view that was used, to look up each table's rule.
            today: Day on which attestations must be valid.

        Returns:
            One record per kept feature, in manifest order.
        """
        named = {v.name: v for v in views}
        records = []
        for entry in self.kept():
            sources = [named[t] for t in entry["tables"]]
            weakest = min(
                sources,
                key=lambda v: asof_view.Timing.order[v.rule.tier(today)],
            )
            rule = weakest.rule
            tier = rule.tier(today)
            if tier in self.leads:
                cutoff, origin = self.leads[tier]
                lead = provenance.Lead(kind=cutoff, seconds=lag * SECONDS)
                attestation = rule.attestation
            else:
                lead = provenance.Lead.unknown()
                origin = provenance.Provenance.NONE
                attestation = None
            records.append(
                provenance.Pedigree(
                    name=entry["name"],
                    origin=provenance.Origin.DERIVED,
                    writer=WRITER,
                    stamp=provenance.Stamp.UNKNOWN,
                    overwritten=provenance.Overwritten.NEVER,
                    definitions=(
                        f"{entry['expression']}; {entry['cutoff_rule']}",
                    ),
                    lead=lead,
                    provenance=origin,
                    availability=provenance.Availability.UNKNOWN,
                    attestation=attestation,
                    reconstruction=rule.check
                    if tier is qualification.Tier.CONFIRMED
                    else None,
                )
            )
        return provenance.Dictionary(fields=tuple(records))

    def enlist(
        self, ledger: scmle.assurance.ledger.ledger.Ledger
    ) -> list[scmle.assurance.ledger.ledger.Hypothesis]:
        """Registers every kept feature as a `synthesized` hypothesis.

        If the number registered then differs from the declared size,
        `plurality` raises `MultiplicityError`, which propagates.

        Args:
            ledger: The hypothesis ledger.

        Returns:
            The registered hypotheses, in manifest order.
        """
        registered = [
            ledger.register(
                scmle.assurance.ledger.ledger.Test.create(
                    name=f"{entry['name']}~target",
                    family=FAMILY,
                    statistic=STATISTIC,
                    null=(
                        f"{entry['name']} is not monotonically associated "
                        "with the target"
                    ),
                    column=entry["name"],
                )
            )
            for entry in self.kept()
        ]
        self.plurality(self.family, ledger)
        logger.info("registered %d synthesized hypotheses", len(registered))
        return registered

    @staticmethod
    def plurality(
        declared: int, ledger: scmle.assurance.ledger.ledger.Ledger
    ) -> int:
        """Requires the registered `synthesized` count to equal the declared.

        Args:
            declared: The declared family size.
            ledger: The hypothesis ledger.

        Returns:
            The number of `synthesized` hypotheses registered.

        Raises:
            MultiplicityError: On a mismatch; the run must fail.
        """
        registered = sum(
            h.spec.family == FAMILY for h in ledger.hypotheses.values()
        )
        if registered != declared:
            logger.error(
                "declared family size %d but %d hypotheses registered",
                declared,
                registered,
            )
            raise MultiplicityError(
                f"declared family size {declared} but {registered} "
                f"{FAMILY} hypotheses are registered"
            )
        return registered
