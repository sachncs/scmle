"""Shared curation evidence for non-tabular dataset foundations."""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import logging
import random
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.modalities import cards

logger = logging.getLogger(__name__)

MIN_HOLDOUT_GROUPS = 3

DIGESTS = {"digests": {"dataset_hash": "dataset"}}
"""The dataset digest, stored under `digests`."""

CURATION = records.Nested(
    renames={
        "sample_count": "samples",
        "release_ready": "ready",
        "unresolved_blocking_findings": "blockers",
    },
    groups={
        **DIGESTS,
        "findings": {"quality_findings": "quality", "risk_findings": "risk"},
    },
)
"""Version 2 of the curation report: single-word keys."""

DATASHEET = records.Nested(
    renames={"sample_count": "samples", "intended_use": "use"}, groups=DIGESTS
)
"""Version 2 of the dataset card: single-word keys."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Curation:
    """JSON-native data-understanding evidence before modelling.

    Attributes:
        modality: Name of the modality the report describes.
        dataset_hash: Order-independent digest of the sample identities.
        samples: Number of samples profiled.
        profile: Modality-specific summary statistics, JSON-native.
        findings: Findings about data quality.
        risk_findings: Findings about risk (leakage, privacy, bias).
        schema_version: Version of the serialised report layout.
        migrations: Version steps of the stored report; version 2 writes
            `digests.dataset`, `samples`, `findings.{quality, risk}`, `ready`
            and `blockers`; the fields keep their names.
        rule: Rule version every modality curation finding carries.
        owner: Owner every modality curation finding names.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (CURATION,)
    rule: ClassVar[str] = "multimodal-curation.v1"
    owner: ClassVar[str] = "data-curation"

    modality: str
    dataset_hash: str
    samples: int
    profile: Mapping[str, Any]
    findings: tuple[data.Finding, ...] = ()
    risk_findings: tuple[data.Finding, ...] = ()
    schema_version: int = records.ORIGIN + len(migrations)

    @property
    def blockers(
        self,
    ) -> tuple[data.Finding, ...]:
        """The blocking findings without a safe review disposition.

        A disposition is safe when it is resolved, waived or a false
        positive. Quality findings come before risk findings.
        """
        safe = {
            data.Disposition.RESOLVED,
            data.Disposition.WAIVED,
            data.Disposition.FALSE_POSITIVE,
        }
        return tuple(
            finding
            for finding in (*self.findings, *self.risk_findings)
            if finding.blocking and finding.disposition not in safe
        )

    @property
    def release(self) -> bool:
        """Whether curation has no unresolved blocking finding."""
        return not self.blockers

    def encode(self) -> dict[str, Any]:
        """Serialises the report to a stable JSON-compatible mapping.

        Returns:
            A dict with the report fields in the version-2 layout, each
            finding as its own dict, the derived `ready` flag and the ids of
            the unresolved blocking findings under `blockers`.
        """
        layout = {
            "modality": self.modality,
            "dataset_hash": self.dataset_hash,
            "sample_count": self.samples,
            "profile": dict(self.profile),
            "quality_findings": [finding.encode() for finding in self.findings],
            "risk_findings": [
                finding.encode() for finding in self.risk_findings
            ],
            "release_ready": self.release,
            "unresolved_blocking_findings": [
                finding.identifier for finding in self.blockers
            ],
        }
        return {
            records.KEY: self.schema_version,
            **records.History(steps=self.migrations).upgrade(
                layout, records.ORIGIN
            ),
        }

    @staticmethod
    def bucket(label: Any) -> str:
        """Names the stable bucket of one label.

        Args:
            label: A label of any type; None is unlabeled.

        Returns:
            `unlabeled` for None, otherwise `<type name>:<label>`.
        """
        return (
            "unlabeled" if label is None else f"{type(label).__name__}:{label}"
        )

    @staticmethod
    def digest(identities: Iterable[str]) -> str:
        """Computes an order-independent digest of sample identities.

        Args:
            identities: Sample identities; each is converted with `str`.

        Returns:
            The SHA-256 hex digest of the sorted identities joined by
            newlines.
        """
        canonical = "\n".join(sorted(str(identity) for identity in identities))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def tally(cls, labels: Iterable[Any]) -> dict[str, int]:
        """Counts labels in stable buckets without interpreting task semantics.

        Args:
            labels: Labels of any type; None counts as unlabeled.

        Returns:
            A dict from bucket (`bucket`) to count, sorted by bucket.
        """
        counts: dict[str, int] = {}
        for label in labels:
            name = cls.bucket(label)
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))

    @classmethod
    def conflict(
        cls,
        items: Iterable[tuple[str, str, Any]],
    ) -> tuple[dict[str, object], ...]:
        """Returns duplicate identities carrying more than one known label.

        Each item contains an identity, source, and optional label.
        Unlabeled samples do not create a conflict by themselves;
        disagreement between two known labels does.

        Args:
            items: Triples of (identity, source, label); label may be None.

        Returns:
            One dict per identity with more than one distinct label bucket,
            with keys `identity`, `sources` (sorted) and `labels` (sorted
            buckets), ordered by identity.
        """
        grouped: dict[str, dict[str, Any]] = {}
        for identity, source, label in items:
            if label is None:
                continue
            record = grouped.setdefault(
                identity, {"sources": set(), "labels": set()}
            )
            record["sources"].add(source)
            record["labels"].add(cls.bucket(label))
        conflicts: list[dict[str, object]] = [
            {
                "identity": identity,
                "sources": sorted(record["sources"]),
                "labels": sorted(record["labels"]),
            }
            for identity, record in grouped.items()
            if len(record["labels"]) > 1
        ]
        logger.debug("found %d conflicting label groups", len(conflicts))
        return tuple(
            sorted(conflicts, key=lambda found: str(found["identity"]))
        )

    @classmethod
    def flaw(
        cls,
        identifier: str,
        severity: data.Severity,
        scope: Mapping[str, Any],
        evidence: Mapping[str, Any],
        remediation: str,
        blocking: bool,
    ) -> data.Finding:
        """Builds one modality curation finding with the shared rule version.

        The finding has confidence 1.0, owner `owner`, rule `rule`, no
        reviewer and the open disposition.

        Args:
            identifier: Identifier of the finding.
            severity: Severity of the finding.
            scope: Description of what the finding affects.
            evidence: Evidence supporting the finding.
            remediation: Action that would resolve the finding.
            blocking: Whether the finding blocks release until resolved.

        Returns:
            The new finding.
        """
        return data.Finding(
            identifier=identifier,
            rule=cls.rule,
            severity=severity,
            confidence=1.0,
            scope=scope,
            evidence=evidence,
            remediation=remediation,
            owner=cls.owner,
            reviewer=None,
            disposition=data.Disposition.OPEN,
            blocking=blocking,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Holdout:
    """The holdout shares and seed of a whole-group split.

    Attributes:
        validation: Share of groups for validation, in [0, 1).
        test: Share of groups for testing, in [0, 1).
        seed: Seed of the shuffle.
    """

    validation: float
    test: float
    seed: int = 0

    def __post_init__(self) -> None:
        """Checks the fractions of the split.

        Raises:
            InputError: If a fraction is outside [0, 1) or the fractions
                sum to 1 or more.
        """
        if not 0 <= self.validation < 1:
            logger.debug(
                "validation fraction %s is outside [0, 1)", self.validation
            )
            raise errors.InputError("validation_fraction must be in [0, 1)")
        if not 0 <= self.test < 1:
            logger.debug("test fraction %s is outside [0, 1)", self.test)
            raise errors.InputError("test_fraction must be in [0, 1)")
        if self.validation + self.test >= 1:
            logger.debug(
                "holdout fractions %s and %s sum to 1 or more",
                self.validation,
                self.test,
            )
            raise errors.InputError(
                "validation_fraction + test_fraction must be < 1"
            )

    def allocate(
        self,
        cohorts: Iterable[str],
        strata: Mapping[str, str] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Shuffles group ids and assigns whole groups to validation and test.

        With at least three groups a non-zero fraction gets at least one
        group; at least one group is always left for training when any
        exists.

        With `strata` (MM-8) the holdouts are drawn stratum by stratum in
        turn: the groups of each stratum are shuffled, the j-th group of a
        stratum of s groups is ranked at j / s, and the holdouts take groups
        in rank order (test first, then validation). Every stratum is
        therefore represented in a holdout as soon as it holds at least as
        many groups as there are strata, and in proportion to its size after
        that; a group is skipped when taking it would leave its stratum
        without a training group.

        Args:
            cohorts: The unique group ids; sorted before the shuffle.
            strata: The stratum (a label bucket) of each group, or None to
                draw without stratification.

        Returns:
            The validation group ids and the test group ids.
        """
        groups = sorted(cohorts)
        randomizer = random.Random(self.seed)  # nosec B311  # noqa: S311 -- a seeded, reproducible data split, not a security use
        randomizer.shuffle(groups)
        tests = int(len(groups) * self.test)
        validations = int(len(groups) * self.validation)
        if self.test and tests == 0 and len(groups) >= MIN_HOLDOUT_GROUPS:
            tests = 1
        if (
            self.validation
            and validations == 0
            and len(groups) >= MIN_HOLDOUT_GROUPS
        ):
            validations = 1
        while tests + validations >= len(groups):
            if validations > 0:
                validations -= 1
            elif tests > 0:
                tests -= 1
            else:
                break
        logger.debug(
            "allocating %d validation and %d test groups of %d",
            validations,
            tests,
            len(groups),
        )
        if strata is None:
            return (
                set(groups[tests : tests + validations]),
                set(groups[:tests]),
            )
        return self.stratify(groups, strata, (validations, tests), randomizer)

    @staticmethod
    def stratify(
        groups: list[str],
        strata: Mapping[str, str],
        counts: tuple[int, int],
        randomizer: random.Random,
    ) -> tuple[set[str], set[str]]:
        """Draws the holdouts stratum by stratum in turn (see `allocate`).

        Args:
            groups: The shuffled group ids.
            strata: The stratum of each group.
            counts: The validation and test group counts.
            randomizer: The shuffle's generator; breaks ties of rank.

        Returns:
            The validation group ids and the test group ids.
        """
        layers: dict[str, list[str]] = {}
        for name in groups:
            layers.setdefault(strata[name], []).append(name)
        ranks = {
            name: (position / len(members), randomizer.random())
            for members in layers.values()
            for position, name in enumerate(members)
        }
        remaining = {
            stratum: len(members) for stratum, members in layers.items()
        }
        validation: set[str] = set()
        test: set[str] = set()
        sides = [(test, counts[1]), (validation, counts[0])]
        for name in sorted(groups, key=ranks.__getitem__):
            available = [side for side, count in sides if len(side) < count]
            if not available:
                break
            if remaining[strata[name]] > 1:
                available[0].add(name)
                remaining[strata[name]] -= 1
        return validation, test


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Datasheet(cards.Card):
    """Human-reviewable card generated from modality curation evidence.

    The card keeps data understanding separate from model quality. Privacy
    and provenance are explicit status fields because a modality adapter
    cannot infer consent, ownership, retention, or access policy from bytes.

    Attributes:
        modality: Name of the modality the card describes.
        dataset_hash: Order-independent digest of the sample identities.
        samples: Number of samples; never negative.
        curation: The curation report as a JSON-native mapping, at either
            version. Its dataset digest and sample count must equal the
            card's.
        use: Statement of what the data may be used for.
        limitations: Non-empty tuple of known limitations.
        provenance: Non-empty mapping of provenance status fields.
        privacy: Non-empty mapping of privacy status fields.
        manifest: Optional manifest that must agree with the card on content
            hash, sample count and modality.
        schema_version: Version of the serialised card layout.
        migrations: Version steps of the stored card; version 2 writes
            `digests.dataset`, `samples` and `use`; the fields keep their
            names. The nested curation report carries its own version.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (DATASHEET,)

    modality: str
    dataset_hash: str
    samples: int
    curation: Mapping[str, Any]
    use: str
    limitations: tuple[str, ...]
    provenance: Mapping[str, str]
    privacy: Mapping[str, str]
    manifest: data.Passport | None = None
    schema_version: int = records.ORIGIN + len(migrations)

    def __post_init__(self) -> None:
        """Rejects a card that is detached from its curation report.

        Raises:
            InputError: If modality, dataset_hash or intended_use is blank,
                sample_count is negative or a bool, limitations is empty or
                holds a blank item, curation is not JSON-native or does not
                serialise to an object, curation disagrees with the card on
                dataset_hash or sample_count, provenance or privacy is empty
                or holds a blank key or value, or the manifest disagrees
                with the card on dataset_hash, sample_count or modality.
            KindError: If manifest is not a Passport.
        """
        self.proofread(
            self.modality,
            self.dataset_hash,
            self.samples,
            self.use,
            self.limitations,
        )
        object.__setattr__(self, "curation", self.roundtrip(self.curation))
        digest, samples = self.identify(self.curation)
        if digest != self.dataset_hash:
            logger.debug("the curation report digest differs from the card")
            raise errors.InputError(
                "curation report does not match dataset_hash"
            )
        if samples != self.samples:
            logger.debug("the curation report count differs from the card")
            raise errors.InputError(
                "curation report does not match sample_count"
            )
        self.govern("provenance", self.provenance)
        self.govern("privacy", self.privacy)
        if self.manifest is not None:
            self.audit(
                self.manifest,
                self.dataset_hash,
                self.samples,
                self.modality,
            )

    @classmethod
    def draft(
        cls,
        modality: str,
        report: Mapping[str, Any],
        limitations: Iterable[str],
        manifest: data.Passport | None = None,
        task: str = "classification",
    ) -> Self:
        """Builds a card without inventing missing governance decisions.

        When the manifest, built here if absent, carries no source owner,
        acquisition method or privacy classification, provenance and privacy
        are marked as not declared, with the action required before
        promotion.

        Args:
            modality: Name of the modality.
            report: A curation report as produced by `Curation.encode`, at
                either version; must hold the dataset digest (str) and the
                sample count (int).
            limitations: Known limitations to record on the card.
            manifest: Manifest to attach. When None, one is built from the
                report and its findings.
            task: Task recorded on a built manifest. It is explicit so
                curation-only callers can use ``not_declared`` instead of
                implying a supervised learning task.

        Returns:
            A new card for the report.

        Raises:
            InputError: If the report lacks a string `dataset_hash` or an
                int `samples`, if the manifest disagrees with the report on
                dataset hash, sample count or modality, or on any validation
                failure of the card itself.
        """
        digest, samples = cls.identify(report)
        if not isinstance(digest, str):
            logger.debug("a curation report holds no dataset hash")
            raise errors.InputError("curation report must contain dataset_hash")
        if not isinstance(samples, int):
            logger.debug("a curation report holds no sample count")
            raise errors.InputError("curation report must contain sample_count")
        if manifest is None:
            manifest = data.Passport(
                identifier=f"{modality}-{digest[:16]}",
                snapshot=digest,
                modality=modality,
                task=task,
                samples=samples,
                digests={"content": digest},
                findings=tuple(
                    data.Finding.decode(finding)
                    for finding in cls.findings(report)
                ),
            )
        cls.audit(manifest, digest, samples, modality)
        provenance, privacy = cls.disclose(manifest)
        logger.info(
            "drafted a %s dataset card of %d samples", modality, samples
        )
        return cls(
            modality=modality,
            dataset_hash=digest,
            samples=samples,
            curation=dict(report),
            use="bounded lifecycle validation and baseline comparison",
            limitations=tuple(limitations),
            provenance=provenance,
            privacy=privacy,
            manifest=manifest,
        )

    def encode(self) -> dict[str, Any]:
        """Serialises the card to a deterministic JSON-native mapping.

        Returns:
            A dict of the card fields in the version-2 layout. Provenance
            and privacy are sorted by key; the manifest is its own dict, or
            None when absent.
        """
        layout = {
            "modality": self.modality,
            "dataset_hash": self.dataset_hash,
            "sample_count": self.samples,
            "curation": dict(self.curation),
            "intended_use": self.use,
            "limitations": list(self.limitations),
            "provenance": dict(sorted(self.provenance.items())),
            "privacy": dict(sorted(self.privacy.items())),
            "manifest": (
                self.manifest.encode() if self.manifest is not None else None
            ),
        }
        return {
            records.KEY: self.schema_version,
            **records.History(steps=self.migrations).upgrade(
                layout, records.ORIGIN
            ),
        }


__all__ = [
    "Curation",
    "Datasheet",
    "Holdout",
]
