"""Deterministic quality checks for explanation evidence."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

from scmle.contracts import errors

logger = logging.getLogger(__name__)

MIN_REPORTS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholds:
    """Declared release thresholds for explanation quality measures.

    Attributes:
        stability: Smallest acceptable stability score in [0, 1], or
            None when stability is not required.
        minimum: Smallest acceptable fidelity score in [0, 1], or
            None when fidelity is not required.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    stability: float | None = None
    minimum: float | None = None

    def __post_init__(self) -> None:
        """Validates every declared threshold.

        A declared threshold that is not a number is rejected by
        `bound` with a `TypeError`.

        Raises:
            ValueError: If neither threshold is declared, or a declared
                threshold is not finite or lies outside [0, 1].
        """
        if self.stability is None and self.minimum is None:
            raise errors.InputError(
                "at least one explanation threshold is required"
            )
        if self.stability is not None:
            self.bound(self.stability, "stability_minimum")
        if self.minimum is not None:
            self.bound(self.minimum, "fidelity_minimum")

    @staticmethod
    def bound(value: float, name: str) -> float:
        """Returns a finite score in the inclusive unit interval.

        Args:
            value: The candidate score.
            name: Name used in the error message.

        Returns:
            `value` as a float.

        Raises:
            TypeError: If `value` is a bool or not an int or float.
            ValueError: If `value` is not finite or lies outside [0, 1].
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise errors.KindError(f"{name} must be numeric")
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise errors.InputError(
                f"{name} must be finite and between 0 and 1"
            )
        return score

    def encode(self) -> dict[str, float | None]:
        """Returns JSON-compatible threshold declarations.

        Returns:
            A mapping with the keys `stability` and `fidelity`, each a float
            or None.
        """
        return {
            "stability": self.stability,
            "fidelity": self.minimum,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Evaluation:
    """Reviewable result of explanation stability and fidelity checks.

    Attributes:
        method: Name of the explanation method that was checked.
        samples: Number of samples the checks covered.
        stability: Measured stability in [0, 1], or None if not
            measured.
        score: Measured fidelity in [0, 1], or None if not
            measured.
        thresholds: The declared thresholds the scores were compared with.
        passed: Whether every declared threshold was met.
        findings: Human-readable statements explaining the outcome.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    method: str
    samples: int
    stability: float | None
    score: float | None
    thresholds: Thresholds
    passed: bool
    findings: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the evaluation record before it is persisted.

        Raises:
            ValueError: If `method` is blank, `samples` is below 1, or
                a present score is not finite or lies outside [0, 1].
            TypeError: If a present score is not numeric or `findings` is
                not a tuple.
        """
        if not self.method.strip():
            raise errors.InputError("method must not be empty")
        if self.samples < 1:
            raise errors.InputError("sample_count must be at least 1")
        if self.stability is not None:
            Thresholds.bound(self.stability, "stability_score")
        if self.score is not None:
            Thresholds.bound(self.score, "fidelity_score")
        if not isinstance(self.findings, tuple):
            raise errors.KindError("findings must be a tuple")

    def encode(self) -> dict[str, Any]:
        """Returns a deterministic JSON-compatible evaluation.

        Returns:
            A mapping of every field, with thresholds as a mapping and
            findings as a list, in the current layout.
        """
        return {
            "method": self.method,
            "samples": self.samples,
            "stability": self.stability,
            "fidelity": self.score,
            "thresholds": self.thresholds.encode(),
            "passed": self.passed,
            "findings": list(self.findings),
        }

    @classmethod
    def assess(
        cls,
        method: str,
        samples: int,
        thresholds: Thresholds,
        *,
        stability: float | None = None,
        fidelity: float | None = None,
    ) -> "Evaluation":
        """Evaluates declared explanation thresholds without inventing measures.

        A declared threshold whose measure is missing fails.

        Args:
            method: Name of the explanation method.
            samples: Number of samples the measures cover.
            thresholds: The declared thresholds.
            stability: Measured stability in [0, 1], or None if not
                measured.
            fidelity: Measured fidelity in [0, 1], or None if not measured.

        Returns:
            The evaluation, with the findings that explain each failure or
            the statement that all thresholds passed.

        A measure that is not a number is rejected by `Thresholds.bound`
        with a `TypeError`. A measure that is not finite or lies outside
        [0, 1], a blank `method` and `samples` below 1 are rejected with a
        `ValueError`.
        """
        if stability is not None:
            Thresholds.bound(stability, "stability")
        if fidelity is not None:
            Thresholds.bound(fidelity, "fidelity")
        findings: list[str] = []
        passed = True
        if thresholds.stability is not None:
            if stability is None:
                passed = False
                findings.append("stability evidence is missing")
            elif stability < thresholds.stability:
                passed = False
                findings.append("stability is below its declared threshold")
        if thresholds.minimum is not None:
            if fidelity is None:
                passed = False
                findings.append("fidelity evidence is missing")
            elif fidelity < thresholds.minimum:
                passed = False
                findings.append("fidelity is below its declared threshold")
        if passed:
            findings.append("all declared explanation thresholds passed")
        logger.info(
            "explanation quality %s for %d samples",
            "passed" if passed else "failed",
            samples,
        )
        return cls(
            method=method,
            samples=samples,
            stability=stability,
            score=fidelity,
            thresholds=thresholds,
            passed=passed,
            findings=tuple(findings),
        )

    @staticmethod
    def fidelity(
        reference: Sequence[float], reconstruction: Sequence[float]
    ) -> float:
        """Returns normalized reconstruction fidelity against reference outputs.

        The score is ``1 - RMSE / baseline_RMSE``, where the baseline
        predicts the mean reference output. A perfect reconstruction scores
        ``1``; a model worse than that baseline scores ``0``. This is a
        predictive agreement measure, not evidence that a feature causes
        the prediction.

        Args:
            reference: Reference outputs; must not be empty.
            reconstruction: Reconstructed outputs, one per reference output.

        Returns:
            The score clipped to [0, 1]. When the reference is constant, 1.0
            for an exact reconstruction and 0.0 otherwise.

        Raises:
            ValueError: If the sequences are empty or differ in length, or
                any value is not finite.
        """
        if len(reference) == 0 or len(reference) != len(reconstruction):
            raise errors.InputError(
                "reference and reconstruction must have equal values"
            )
        expected = [float(value) for value in reference]
        rebuilt = [float(value) for value in reconstruction]
        if any(not math.isfinite(value) for value in (*expected, *rebuilt)):
            raise errors.InputError("fidelity values must be finite")
        mean = sum(expected) / len(expected)
        baseline = math.sqrt(
            sum((value - mean) ** 2 for value in expected) / len(expected)
        )
        error = math.sqrt(
            sum(
                (actual - predicted) ** 2
                for actual, predicted in zip(expected, rebuilt, strict=True)
            )
            / len(expected)
        )
        if baseline == 0.0:
            return 1.0 if error == 0.0 else 0.0
        return max(0.0, min(1.0, 1.0 - error / baseline))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ranking:
    """The feature ranking one explanation report states.

    Attributes:
        features: The stripped feature names in rank order, strongest
            first; unique and non-empty.
    """

    features: tuple[str, ...]

    @classmethod
    def decode(cls, report: Mapping[str, Any]) -> "Ranking":
        """Reads a validated feature ranking from one explanation report.

        Args:
            report: An explanation report whose `features` entry is a list
                of mappings, each with a string `feature` name, in rank
                order.

        Returns:
            The ranking of the stripped feature names in report order.

        Raises:
            ValueError: If `features` is missing, not a list or empty, an
                item is not a mapping with a string `feature`, or a name is
                blank or repeated.
        """
        features = report.get("features")
        if not isinstance(features, list) or not features:
            raise errors.InputError(
                "explanation report needs a non-empty features list"
            )
        ranking: list[str] = []
        for item in features:
            if not isinstance(item, Mapping) or not isinstance(
                item.get("feature"), str
            ):
                raise errors.InputError(
                    "explanation features need string feature names"
                )
            feature = item["feature"].strip()
            if not feature or feature in ranking:
                raise errors.InputError(
                    "explanation feature names must be unique and set"
                )
            ranking.append(feature)
        return cls(features=tuple(ranking))

    @classmethod
    def overlap(
        cls, reports: Sequence[Mapping[str, Any]], top: int | None = None
    ) -> float:
        """Returns mean pairwise top-k overlap across repeated explanations.

        Top-k overlap is intentionally transparent: a score of ``1`` means
        every repeated explanation selected the same features, while ``0``
        means no selected features overlapped. It does not claim causal
        validity.

        Args:
            reports: Two or more explanation reports in the form read by
                `decode`.
            top: Number of leading features compared. When None or 0, the
                smallest feature count among the reports is used.

        Returns:
            The mean Jaccard overlap of the top-k feature sets over all
            pairs of reports, in [0, 1].

        Raises:
            ValueError: If fewer than two reports are given, a report is not
                a valid explanation report, `top` is negative, or `top`
                exceeds the feature count of any report.
        """
        if len(reports) < MIN_REPORTS:
            raise errors.InputError(
                "at least two explanation reports are required"
            )
        rankings = [cls.decode(report).features for report in reports]
        limit = top or min(len(ranking) for ranking in rankings)
        if limit < 1:
            raise errors.InputError("top_k must be at least 1")
        if any(limit > len(ranking) for ranking in rankings):
            raise errors.InputError(
                "top_k cannot exceed a report's feature count"
            )
        selected = [set(ranking[:limit]) for ranking in rankings]
        overlaps: list[float] = []
        for left in range(len(selected)):
            for right in range(left + 1, len(selected)):
                union = selected[left] | selected[right]
                overlaps.append(
                    len(selected[left] & selected[right]) / len(union)
                )
        return sum(overlaps) / len(overlaps)

    @staticmethod
    def decompose(
        sample: str,
        names: Sequence[str],
        values: Sequence[float],
        coefficients: Sequence[float],
        top: int = 10,
    ) -> dict[str, object]:
        """Builds a deterministic local ranking from linear contributions.

        The returned ranking is an explanation of the supplied feature
        representation. It deliberately does not infer meaning for the
        features or make a causal claim about the raw input.

        Args:
            sample: Stable identity of the explained sample.
            names: Feature names in matrix-column order.
            values: One feature row in the same order as ``names``.
            coefficients: Model coefficients for the explained class.
            top: Maximum number of ranked terms to return.

        Returns:
            A report in the form read by `decode`: the `sample_id`,
            `features` (the `top` largest absolute contributions, as
            `feature` and signed `importance`) and `terms` (the same pairs
            as lists), strongest first, ties broken by name.

        Raises:
            ValueError: If `sample` is blank, `top` is outside 1 to the
                number of features, the three sequences differ in length,
                names are blank or repeated, or a contribution is not
                finite.
        """
        if not sample.strip():
            raise errors.InputError("sample_id must not be empty")
        if not 1 <= top <= len(names):
            raise errors.InputError(
                "top_k must be within the feature-name count"
            )
        if len(names) != len(values) or len(values) != len(coefficients):
            raise errors.InputError(
                "feature names, values, and coefficients must align"
            )
        ordered = tuple(names)
        if len(set(ordered)) != len(ordered) or any(
            not name.strip() for name in ordered
        ):
            raise errors.InputError(
                "feature names must be unique and non-empty"
            )
        contributions = []
        for name, value, coefficient in zip(
            ordered, values, coefficients, strict=True
        ):
            contribution = float(value) * float(coefficient)
            if not math.isfinite(contribution):
                raise errors.InputError("linear contributions must be finite")
            contributions.append((name, contribution))
        ranked = sorted(
            contributions,
            key=lambda item: (-abs(item[1]), item[0]),
        )[:top]
        return {
            "sample_id": sample,
            "features": [
                {"feature": name, "importance": contribution}
                for name, contribution in ranked
            ],
            "terms": [[name, contribution] for name, contribution in ranked],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Truth:
    """Independent reference ranking for one explanation contract.

    The reference is caller-owned evidence. This type deliberately stores a
    ranking of declared feature names rather than pretending that a feature
    ranking proves raw-modality causality.

    Attributes:
        method: Name of the explanation method the reference applies to.
        reference: Description of where the reference ranking comes from.
        features: Feature names that the explanation is expected to
            rank at the top; unique and non-empty.
        overlap: Smallest acceptable fraction of the expected
            features found in the observed top ranking, in [0, 1].
        limitations: Stated limits of the reference.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    method: str
    reference: str
    features: tuple[str, ...]
    overlap: float = 1.0
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates the independent reference declaration.

        An `overlap` that is not a number is rejected by
        `Thresholds.bound` with a `TypeError`.

        Raises:
            ValueError: If `method`, `reference`, or any expected feature or
                limitation is blank, if no expected features are given or
                they repeat, or if `overlap` is not finite or lies
                outside [0, 1].
        """
        if not self.method.strip():
            raise errors.InputError("method must not be empty")
        if not self.reference.strip():
            raise errors.InputError("reference must not be empty")
        if not self.features:
            raise errors.InputError("expected_features must not be empty")
        if len(set(self.features)) != len(self.features):
            raise errors.InputError("expected_features must be unique")
        if any(not feature.strip() for feature in self.features):
            raise errors.InputError(
                "expected_features must not contain empty values"
            )
        Thresholds.bound(self.overlap, "minimum_overlap")
        if any(not limitation.strip() for limitation in self.limitations):
            raise errors.InputError("limitations must not contain empty values")

    def encode(self) -> dict[str, object]:
        """Returns the reference declaration as JSON-native evidence.

        Returns:
            A mapping of every field, with sequences as lists, in the
            current layout.
        """
        return {
            "method": self.method,
            "reference": self.reference,
            "expected": list(self.features),
            "overlap": self.overlap,
            "limitations": list(self.limitations),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """Reviewable comparison between an explanation and its reference.

    Attributes:
        sample: Identity of the explained sample.
        method: Name of the explanation method.
        reference: Description of the reference ranking's source.
        features: Feature names expected at the top.
        observed: Top features the explanation actually ranked, as
            many as there are expected features.
        score: Fraction of the expected features that were observed,
            in [0, 1].
        overlap: Smallest overlap that passes, in [0, 1].
        passed: Whether `score` reached `overlap`.
        findings: Human-readable statements explaining the outcome.
        limitations: Stated limits of the reference.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    sample: str
    method: str
    reference: str
    features: tuple[str, ...]
    observed: tuple[str, ...]
    score: float
    overlap: float
    passed: bool
    findings: tuple[str, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the comparison before it is persisted.

        A score that is not a number is rejected by `Thresholds.bound`
        with a `TypeError`.

        Raises:
            ValueError: If `sample`, `method` or `reference` is blank, or
                a score is not finite or lies outside [0, 1].
            TypeError: If `findings` is not a tuple.
        """
        if not self.sample.strip():
            raise errors.InputError("sample_id must not be empty")
        if not self.method.strip():
            raise errors.InputError("method must not be empty")
        if not self.reference.strip():
            raise errors.InputError("reference must not be empty")
        Thresholds.bound(self.score, "overlap_score")
        Thresholds.bound(self.overlap, "minimum_overlap")
        if not isinstance(self.findings, tuple):
            raise errors.KindError("findings must be a tuple")

    def encode(self) -> dict[str, object]:
        """Returns the comparison as deterministic JSON-native evidence.

        Returns:
            A mapping of every field plus `status` set to "available", with
            sequences as lists, in the current layout.
        """
        return {
            "status": "available",
            "sample": self.sample,
            "method": self.method,
            "reference": self.reference,
            "expected": list(self.features),
            "observed": list(self.observed),
            "agreement": self.score,
            "overlap": self.overlap,
            "passed": self.passed,
            "findings": list(self.findings),
            "limitations": list(self.limitations),
        }

    @classmethod
    def judge(
        cls,
        truth: Truth,
        report: Mapping[str, Any],
        sample: str,
    ) -> "Comparison":
        """Compares an explanation ranking with an independent reference.

        The score is the fraction of expected features found in the
        observed top-k ranking, where k is the number of expected features.
        It is a transparent agreement measure, not a causal or semantic
        validity claim.

        Args:
            truth: The independent reference ranking.
            report: The explanation report to check, in the form read by
                `Ranking.decode`.
            sample: Identity of the explained sample.

        Returns:
            The comparison, with the observed top features, the overlap
            score and whether it reached the reference's minimum overlap.

        An invalid report is rejected by `Ranking.decode` with a
        `ValueError`, and a blank `sample` by the record with a
        `ValueError`.

        Raises:
            TypeError: If `truth` is not a `Truth`.
        """
        if not isinstance(truth, Truth):
            raise errors.KindError("ground_truth must be Truth")
        ranking = Ranking.decode(report).features
        observed = ranking[: len(truth.features)]
        expected = set(truth.features)
        overlap = len(expected & set(observed)) / len(expected)
        passed = overlap >= truth.overlap
        findings = (
            ("independent explanation reference passed",)
            if passed
            else (
                "independent explanation reference overlap is below threshold",
            )
        )
        return cls(
            sample=sample,
            method=truth.method,
            reference=truth.reference,
            features=truth.features,
            observed=observed,
            score=overlap,
            overlap=truth.overlap,
            passed=passed,
            findings=findings,
            limitations=truth.limitations,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Suite:
    """Bounded suite result for independent explanation references.

    Attributes:
        samples: Number of samples in the held-out suite.
        references: Number of samples that have a reference; between 0
            and `samples`.
        evaluations: One comparison per referenced sample.
        passed: Whether every sample has a reference and every comparison
            passed.
        findings: Human-readable statements explaining the outcome.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    samples: int
    references: int
    evaluations: tuple[Comparison, ...]
    passed: bool
    findings: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates suite cardinality and evaluation consistency.

        Raises:
            ValueError: If `samples` is below 1, `references` is
                negative or exceeds `samples`, or it differs from the
                number of evaluations.
            TypeError: If `findings` is not a tuple.
        """
        if self.samples < 1:
            raise errors.InputError("sample_count must be at least 1")
        if self.references < 0 or self.references > self.samples:
            raise errors.InputError(
                "reference_count must be within sample_count"
            )
        if self.references != len(self.evaluations):
            raise errors.InputError("reference_count must match evaluations")
        if not isinstance(self.findings, tuple):
            raise errors.KindError("findings must be a tuple")

    @property
    def status(self) -> str:
        """The suite status.

        It is "not_available" when no sample has a reference, "partial" when
        only some do, and "available" when all do.
        """
        if self.references == 0:
            return "not_available"
        if self.references < self.samples:
            return "partial"
        return "available"

    def encode(self) -> dict[str, object]:
        """Returns deterministic suite evidence.

        Returns:
            A mapping with the status, counts, the smallest and mean overlap
            score (None when there are no evaluations), the pass flag, the
            findings and the per-sample evaluations as mappings.
        """
        overlaps = tuple(evaluation.score for evaluation in self.evaluations)
        return {
            "status": self.status,
            "samples": self.samples,
            "references": self.references,
            "minimum_overlap_score": min(overlaps) if overlaps else None,
            "mean_overlap_score": (
                sum(overlaps) / len(overlaps) if overlaps else None
            ),
            "passed": self.passed,
            "findings": list(self.findings),
            "evaluations": [
                evaluation.encode() for evaluation in self.evaluations
            ],
        }

    @classmethod
    def referee(
        cls,
        count: int,
        references: Sequence[tuple[Truth, Mapping[str, Any], str]],
    ) -> "Suite":
        """Evaluates independent references across a bounded held-out suite.

        A partial reference set fails closed. This prevents a caller from
        receiving a green suite result after annotating only convenient
        samples.

        Args:
            count: Number of samples in the held-out suite.
            references: One (reference, explanation report, sample id)
                triple for each sample that has a reference.

        Returns:
            The suite result. It passes only when every sample has a
            reference and every comparison passed.

        A reference that is not a `Truth` is rejected with a `TypeError`,
        and an invalid report or blank sample id with a `ValueError`, by
        `Comparison.judge`.

        Raises:
            ValueError: If `count` is below 1 or there are more references
                than samples.
        """
        if count < 1:
            raise errors.InputError("sample_count must be at least 1")
        if len(references) > count:
            raise errors.InputError("references cannot exceed sample_count")
        evaluations = tuple(
            Comparison.judge(truth, report, sample)
            for truth, report, sample in references
        )
        if not evaluations:
            findings = ("independent explanation references are missing",)
            passed = False
        elif len(evaluations) < count:
            findings = ("independent explanation references are incomplete",)
            passed = False
        elif all(evaluation.passed for evaluation in evaluations):
            findings = ("all independent explanation references passed",)
            passed = True
        else:
            findings = (
                "one or more independent explanation references failed",
            )
            passed = False
        logger.info(
            "explanation reference suite %s with %d of %d references",
            "passed" if passed else "failed",
            len(evaluations),
            count,
        )
        return cls(
            samples=count,
            references=len(evaluations),
            evaluations=evaluations,
            passed=passed,
            findings=findings,
        )
