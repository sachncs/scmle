"""Training-time reference distributions that production data is compared to.

Reference profiles are computed once from the development data (and the
model's held-out predictions) and stored in the bundle, so monitoring needs no
access to the training data.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import artifacts
from scmle.contracts import data
from scmle.contracts import records
from scmle.data.validation import columns

logger = logging.getLogger(__name__)

DECILES = tuple(numpy.linspace(0.1, 0.9, 9))
MAX_CATEGORIES = 50
OTHER = "__other__"
EPSILON = 1e-4
NOISE_TAIL = 1.5


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reference(abc.ABC):
    """Reference distribution of one column or score.

    Attributes:
        missing: Share of missing values in the reference data.
        rows: Number of non-missing reference observations (drives the
            sampling-noise floor of PSI).
        kind: Discriminator used when persisting.
        members: Each registered kind to its class.
    """

    missing: float
    rows: int = 0
    kind: ClassVar[str]
    members: ClassVar[dict[str, type["Reference"]]] = {}

    def __init_subclass__(cls) -> None:
        """Registers a subclass under its kind.

        `dataclasses` rebuilds a slotted class, so the rebuilt class
        registers too and replaces the first one under the same kind.
        """
        if "kind" in vars(cls):
            Reference.members[cls.kind] = cls

    @staticmethod
    def divergence(expected: numpy.ndarray, actual: numpy.ndarray) -> float:
        """Computes PSI between two discrete distributions.

        Args:
            expected: Reference proportions.
            actual: Observed proportions (same bins).

        Returns:
            The PSI; ~0 for identical distributions, >0.25 is a large shift.
        """
        e = numpy.clip(numpy.asarray(expected, dtype=float), EPSILON, None)
        a = numpy.clip(numpy.asarray(actual, dtype=float), EPSILON, None)
        return float(numpy.sum((a - e) * numpy.log(a / e)))

    @classmethod
    def decode(cls, record: records.Layout) -> "Reference":
        """Rebuilds a reference from `encode` output.

        Args:
            record: A dict produced by `encode`.

        Returns:
            The reference of the class registered for the record's kind; a
            kind with no class is read as categorical.
        """
        member = Reference.members.get(
            record["kind"], Reference.members["categorical"]
        )
        return member.restore(record)

    @classmethod
    @abc.abstractmethod
    def restore(cls, record: records.Layout) -> "Reference":
        """Builds this kind of reference from its current record.

        Args:
            record: A dict produced by `encode`, at the current spelling.

        Returns:
            The reference.
        """

    @abc.abstractmethod
    def proportions(self, values: pandas.Series) -> numpy.ndarray:
        """Bins new values into this reference's bins as proportions.

        Args:
            values: New observations.

        Returns:
            The share of the (non-missing) values in each bin, in the order of
            `expected()`; all zeros if there are no values.
        """

    @abc.abstractmethod
    def expected(self) -> numpy.ndarray:
        """Returns the reference proportions.

        Returns:
            The reference share of each bin.
        """

    @abc.abstractmethod
    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict that `decode` can rebuild this reference from.
        """

    def psi(self, values: pandas.Series) -> float:
        """Computes the raw PSI of new values against this reference.

        Args:
            values: New observations.

        Returns:
            The population stability index, without the noise floor removed.
        """
        return self.divergence(self.expected(), self.proportions(values))

    def estimate(self, new_rows: int) -> float:
        """Estimates the PSI level that sampling noise alone produces.

        With few observations PSI is positive even without drift: its mean is
        about `(bins - 1) * (1/n_reference + 1/n_new)` (verified by simulation)
        and its 95th percentile about twice that, so the floor is scaled by
        `NOISE_TAIL`. Comparing PSI to fixed thresholds without removing this
        floor causes false alarms.

        Args:
            new_rows: Number of non-missing new observations.

        Returns:
            The floor; 0.0 if either sample size is not positive.
        """
        if self.rows <= 0 or new_rows <= 0:
            return 0.0
        bins = len(self.expected())
        return NOISE_TAIL * (bins - 1) * (1.0 / self.rows + 1.0 / new_rows)

    def adjust(self, values: pandas.Series) -> float:
        """Computes PSI minus its sampling-noise floor, never below zero.

        Args:
            values: New observations.

        Returns:
            The adjusted PSI.
        """
        raw = self.psi(values)
        floor = self.estimate(int(values.notna().sum()))
        return max(raw - floor, 0.0)

    def rate(
        self,
        values: pandas.Series,  # noqa: ARG002 -- subclasses override with this signature
    ) -> float:
        """Computes the share of new values outside the reference domain.

        Args:
            values: New observations.

        Returns:
            0.0 here; subclasses with a defined domain override it.
        """
        return 0.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Deciles(Reference):
    """Decile-binned numeric distribution.

    Attributes:
        edges: Interior bin edges.
        fractions: Reference proportion per bin.
    """

    edges: tuple[float, ...] = ()
    fractions: tuple[float, ...] = ()
    kind: ClassVar[str] = "numeric"

    @classmethod
    def fit(cls, values: pandas.Series) -> Self:
        """Learns decile edges from reference values.

        Args:
            values: Reference observations; non-finite values count as missing.

        Returns:
            The reference, with the unique decile edges and the share of values
            in each bin.
        """
        numeric = columns.Quantitative.scrub(values)
        present = numeric.dropna().to_numpy(dtype=float)
        edges = (
            tuple(numpy.unique(numpy.quantile(present, DECILES)))
            if len(present)
            else ()
        )
        missing = float(numeric.isna().mean())
        reference = cls(missing=missing, rows=len(present), edges=edges)
        fractions = tuple(reference.proportions(numeric))
        return cls(
            missing=missing, rows=len(present), edges=edges, fractions=fractions
        )

    @classmethod
    def restore(cls, record: records.Layout) -> Self:
        """Builds a decile reference from its record.

        Args:
            record: A dict produced by `encode`.

        Returns:
            The reference.
        """
        return cls(
            missing=record["missing"],
            rows=record["rows"],
            edges=tuple(record["edges"]),
            fractions=tuple(record["fractions"]),
        )

    def proportions(self, values: pandas.Series) -> numpy.ndarray:
        """Bins values by the stored edges.

        Args:
            values: New observations; values that are not numeric are ignored.

        Returns:
            The share of numeric values in each bin.
        """
        numeric = (
            pandas.to_numeric(values, errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        bins = numpy.searchsorted(
            numpy.asarray(self.edges), numeric, side="right"
        )
        counts = numpy.bincount(bins, minlength=len(self.edges) + 1).astype(
            float
        )
        total = counts.sum()
        return counts / total if total else counts

    def expected(self) -> numpy.ndarray:
        """Returns the stored proportions.

        Returns:
            The reference share of each bin.
        """
        return numpy.asarray(self.fractions, dtype=float)

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict with the kind, missing rate (as `missing`), row count,
            edges and fractions.
        """
        return {
            "kind": self.kind,
            "missing": self.missing,
            "rows": self.rows,
            "edges": list(self.edges),
            "fractions": list(self.fractions),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Frequencies(Reference):
    """Category frequency distribution.

    A category seen in fewer than `artifacts.FLOOR` reference rows is kept
    under its `artifacts.Cloak.token`, never by name, and new values are matched
    to it through the same token.

    Attributes:
        frequencies: Reference proportion per category (plus `__other__`).
        salt: Hex key of the tokens in `frequencies`; empty when every
            category is kept by name.
    """

    frequencies: dict[str, float] = dataclasses.field(default_factory=dict)
    salt: str = ""
    kind: ClassVar[str] = "categorical"

    @classmethod
    def fit(cls, values: pandas.Series) -> Self:
        """Learns category frequencies from reference values.

        Args:
            values: Reference observations.

        Returns:
            The reference, keeping the `MAX_CATEGORIES` most frequent categories
            and pooling the rest under `__other__`.
        """
        present = values.dropna().astype(str)
        counts = present.value_counts().head(MAX_CATEGORIES)
        levels = {str(k): int(v) for k, v in counts.items()}
        cloak = artifacts.Cloak.derive({"": levels})
        stored = cloak.conceal(levels)
        rows = max(len(present), 1)
        frequencies = {
            stored[str(k)]: float(v) / rows for k, v in counts.items()
        }
        frequencies[OTHER] = max(0.0, 1.0 - sum(frequencies.values()))
        hidden = any(k != v for k, v in stored.items())
        return cls(
            missing=float(values.isna().mean()),
            rows=len(present),
            frequencies=frequencies,
            salt=cloak.key if hidden else "",
        )

    @classmethod
    def restore(cls, record: records.Layout) -> Self:
        """Builds a frequency reference from its record.

        Args:
            record: A dict produced by `encode`.

        Returns:
            The reference.
        """
        return cls(
            missing=record["missing"],
            rows=record["rows"],
            frequencies=record["frequencies"],
            salt=str(record.get("salt", "")),
        )

    def store(self, value: str) -> str:
        """The key under which a value is counted.

        Args:
            value: A new observation as text.

        Returns:
            `value` when kept by name, its token when kept as one, else
            `__other__`.
        """
        if value in self.frequencies and value != OTHER:
            return value
        if self.salt:
            hidden = artifacts.Cloak(key=self.salt).token(value)
            if hidden in self.frequencies:
                return hidden
        return OTHER

    def levels(self) -> list[str]:
        """Lists the category names in a stable order.

        Returns:
            The sorted category names, including `__other__`.
        """
        return sorted(self.frequencies)

    def proportions(self, values: pandas.Series) -> numpy.ndarray:
        """Counts new values per reference category (unknown -> other).

        Args:
            values: New observations.

        Returns:
            The share of values in each category, in `levels()` order.
        """
        counts = values.dropna().astype(str).map(self.store).value_counts()
        vector = numpy.array(
            [float(counts.get(level, 0.0)) for level in self.levels()]
        )
        total = vector.sum()
        return vector / total if total else vector

    def expected(self) -> numpy.ndarray:
        """Returns reference proportions in `levels()` order.

        Returns:
            The reference share of each category.
        """
        return numpy.array([self.frequencies[level] for level in self.levels()])

    def rate(self, values: pandas.Series) -> float:
        """Computes the share of new values with a category unseen in training.

        Args:
            values: New observations.

        Returns:
            The share of non-missing values not among the reference categories;
            0.0 if there are none.
        """
        present = values.dropna().astype(str)
        if present.empty:
            return 0.0
        return float((present.map(self.store) == OTHER).mean())

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict with the kind, missing rate (as `missing`), row count,
            frequencies and, when any category is a token, the token key.
        """
        record = {
            "kind": self.kind,
            "missing": self.missing,
            "rows": self.rows,
            "frequencies": self.frequencies,
        }
        if self.salt:
            record["salt"] = self.salt
        return record


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Baseline:
    """Reference distributions of every feature and of the model's output.

    Attributes:
        features: Reference per feature column.
        output: Reference of the model's score / predicted class.
        name: What `output` describes.
        metrics: Held-out metrics at training time.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 3

    features: dict[str, Reference]
    output: Reference
    name: str
    metrics: dict[str, float]

    @classmethod
    def build(
        cls,
        features: pandas.DataFrame,
        plan: data.Blueprint,
        output: pandas.Series,
        name: str,
        metrics: dict[str, float],
    ) -> Self:
        """Builds the profile from reference data.

        Args:
            features: Reference feature rows.
            plan: Feature columns by kind.
            output: The model's score (numeric) or predicted class (categorical)
                on held-out rows.
            name: Description of `output`.
            metrics: Held-out metrics at training time.

        Returns:
            The profile, with a reference for each numeric and
            categorical column of `plan` present in `features`, and one for
            the output.
        """
        references: dict[str, Reference] = {}
        for column in plan.numeric:
            if column in features.columns:
                references[column] = Deciles.fit(features[column])
        for column in plan.categorical:
            if column in features.columns:
                references[column] = Frequencies.fit(features[column])
        numeric_output = pandas.api.types.is_numeric_dtype(output)
        output_reference = (
            Deciles.fit(output) if numeric_output else Frequencies.fit(output)
        )
        return cls(
            features=references,
            output=output_reference,
            name=name,
            metrics=metrics,
        )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict with the feature references, the output reference, its name
            and the reference metrics, at the current `schema_version`.
        """
        return {
            records.KEY: self.current,
            "features": {k: v.encode() for k, v in self.features.items()},
            "output": self.output.encode(),
            "name": self.name,
            "metrics": self.metrics,
        }

    @classmethod
    def decode(cls, record: dict[str, Any]) -> Self:
        """Rebuilds a profile from `encode` output.

        The bundle checks the stored file's checksum before this reads it.

        Args:
            record: A dict produced by `encode`.

        Returns:
            The profile.

        Raises:
            InputError: If the version is not the current one.
        """
        values = records.Version(cls.current, "baseline").load(record)
        return cls(
            features={
                k: Reference.decode(v) for k, v in values["features"].items()
            },
            output=Reference.decode(values["output"]),
            name=values["name"],
            metrics=values["metrics"],
        )
