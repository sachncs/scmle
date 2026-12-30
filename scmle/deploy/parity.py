"""Golden-record parity: the same records give the same outputs everywhere.

The reference model is written out by hand (`model_spec.json`): a logistic
function with fixed medians, scalings and coefficients, so nothing is fitted
and no platform can train a slightly different model. The expected outputs
are computed in closed form with numpy alone, independently of scikit-learn,
and compared with what a serving path returns under tolerances that were
declared before the comparison (`tolerances.json`).
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar
import urllib.error
import urllib.parse
import urllib.request

import numpy
import pandas
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from scmle.artifacts import bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import serving

logger = logging.getLogger(__name__)

MISSING_CATEGORY = "__missing__"
POSITIVE_CLASS_THRESHOLD = 0.5
REMOTE_URL_SCHEMES = ("http", "https")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tolerance:
    """How closely one environment must match the reference.

    Attributes:
        probability: Largest allowed absolute difference in the class-1
            probability, in [0, 1).
        label: Label comparison mode; only "exact" is supported.
    """

    probability: float
    label: str = "exact"

    @classmethod
    def load(cls, stored: Mapping[str, Any]) -> "Tolerance":
        """Builds a tolerance from its stored form in `tolerances.json`.

        Args:
            stored: The stored tolerance (`probability_abs`, `label`).

        Returns:
            The tolerance.
        """
        return cls(
            probability=stored["probability_abs"],
            label=stored.get("label", "exact"),
        )

    def __post_init__(self) -> None:
        """Validates the tolerance.

        Raises:
            ConfigError: If `label` is not "exact" or `probability` is
                outside [0, 1).
        """
        if self.label != "exact":
            raise errors.ConfigError("labels are compared exactly")
        if not (0 <= self.probability < 1):
            raise errors.ConfigError("probability_abs must be in [0, 1)")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Goldens:
    """Reference model, records and declared tolerances.

    Attributes:
        spec: The hand-written model specification.
        records: The input records.
        process: Tolerance for a comparison within one process.
        environment: Tolerance for a comparison across environments.
    """

    spec: dict[str, Any]
    records: list[dict[str, Any]]
    process: Tolerance
    environment: Tolerance

    @staticmethod
    def read(path: str | pathlib.Path) -> dict[str, Any]:
        """Reads a JSON object from `path`.

        Args:
            path: The JSON file.

        Returns:
            The parsed top-level object.

        Raises:
            ArtifactError: If the file cannot be read or decoded, or does not
                hold a JSON object.
        """
        try:
            record = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise errors.ArtifactError(f"cannot read {path}") from error
        if not isinstance(record, dict):
            raise errors.ArtifactError(f"{path} is not a JSON object")
        return record

    @classmethod
    def load(cls, directory: str | pathlib.Path) -> "Goldens":
        """Loads the golden files from `directory`.

        Args:
            directory: Folder with `tolerances.json`, `model_spec.json` and
                `records.json`.

        Returns:
            The golden set. A file that cannot be read or is not a JSON
            object makes `read` raise `ArtifactError`; a missing key in a
            file raises `KeyError`.
        """
        root = pathlib.Path(directory)
        tolerances = cls.read(root / "tolerances.json")
        return cls(
            spec=cls.read(root / "model_spec.json"),
            records=cls.read(root / "records.json")["records"],
            process=Tolerance.load(tolerances["same_process"]),
            environment=Tolerance.load(tolerances["cross_environment"]),
        )

    def tolerance(self, level: str) -> Tolerance:
        """Selects the tolerance of a comparison level.

        Args:
            level: `same_process` selects that tolerance; any other value
                selects the `cross_environment` tolerance.

        Returns:
            The tolerance.
        """
        return self.process if level == "same_process" else self.environment

    @classmethod
    def crosscheck(
        cls,
        url: str,
        directory: str | pathlib.Path,
        level: str = "cross_environment",
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Sends the golden records to a running service and compares.

        Posts the records to `<url>/predict` and compares the answer with
        `expected.json` from `directory`.

        Args:
            url: Base URL of the service.
            directory: Folder with the golden files and `expected.json`.
            level: `same_process` selects that tolerance; any other value
                selects the `cross_environment` tolerance.
            timeout: Seconds to wait for the answer.

        Returns:
            The parity report as a dictionary, plus the model version,
            artifact digest and level. The report is marked failed when the
            response lacks any key in `serving.RESPONSE_KEYS`. On an HTTP
            error status, or a response that is not an object with
            `predictions` and `probabilities`, only `passed` (False) and
            `mismatches` are returned (with `level` for the latter). An
            unreadable golden file raises `ArtifactError` from `read`; other
            network errors propagate.

        Raises:
            InputError: If `url` does not use http or https.
        """
        if urllib.parse.urlsplit(url).scheme not in REMOTE_URL_SCHEMES:
            logger.debug("refused a service URL that is not http(s)")
            raise errors.InputError(f"url must use http or https, got {url!r}")
        root = pathlib.Path(directory)
        golden = cls.load(root)
        expected = cls.read(root / "expected.json")
        request = urllib.request.Request(  # noqa: S310 -- scheme checked above
            url.rstrip("/") + "/predict",
            json.dumps({"records": golden.records}).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(  # noqa: S310 -- scheme checked above  # nosec B310
                request, timeout=timeout
            ) as reply:
                body = json.loads(reply.read())
        except urllib.error.HTTPError as error:
            # handled: returned as failed parity with HTTP code
            return {"passed": False, "mismatches": [f"HTTP {error.code}"]}
        if (
            not isinstance(body, dict)
            or "predictions" not in body
            or "probabilities" not in body
        ):
            return {
                "passed": False,
                "mismatches": ["response lacks predictions or probabilities"],
                "level": level,
            }
        report = Parity.compare(
            expected,
            body["predictions"],
            body["probabilities"],
            golden.tolerance(level),
        ).encode()
        missing = [key for key in serving.RESPONSE_KEYS if key not in body]
        if missing:
            report["passed"] = False
            report["mismatches"].append(f"response lacks {missing}")
        report.update(
            model_version=body.get("model_version"),
            artifact_digest=body.get("artifact_digest"),
            level=level,
        )
        return report


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Parity:
    """The outcome of one comparison.

    Attributes:
        passed: Whether labels and probabilities were all within tolerance.
        records: Number of expected records.
        error: Largest absolute class-1 probability
            difference; infinite when the output count was wrong.
        tolerance: The probability tolerance applied.
        mismatches: Description of each difference found.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"max_probability_error": "error"}
    )

    passed: bool
    records: int
    error: float
    tolerance: float
    mismatches: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Converts the report to a JSON-compatible record.

        Returns:
            A dictionary with one entry per attribute; the mismatches are a
            list.
        """
        return self.spelling.write(
            {
                "passed": self.passed,
                "records": self.records,
                "max_probability_error": self.error,
                "tolerance": self.tolerance,
                "mismatches": list(self.mismatches),
            }
        )

    @classmethod
    def compare(
        cls,
        expected: dict[str, Any],
        predictions: list[Any],
        probabilities: list[list[float]],
        tolerance: Tolerance,
    ) -> "Parity":
        """Compares a serving path's outputs with the expected ones.

        Args:
            expected: Output of `Model.expect`.
            predictions: Labels returned by the serving path.
            probabilities: Class probabilities per record, with class 1 in
                column 1.
            tolerance: The tolerance to apply.

        Returns:
            The report; failed with an infinite error if the output count
            differs from the expected one.
        """
        mismatches = []
        count = len(expected["labels"])
        if len(predictions) != count or len(probabilities) != count:
            return cls(
                passed=False,
                records=count,
                error=float("inf"),
                tolerance=tolerance.probability,
                mismatches=(
                    f"expected {count} outputs, got {len(predictions)}",
                ),
            )
        worst = 0.0
        for index in range(count):
            if int(predictions[index]) != expected["labels"][index]:
                mismatches.append(f"record {index}: label differs")
            error = abs(
                float(probabilities[index][1])
                - expected["probability_of_class_1"][index]
            )
            worst = max(worst, error)
            if error > tolerance.probability:
                mismatches.append(
                    f"record {index}: probability off by {error:.3g}"
                )
        return cls(
            passed=not mismatches,
            records=count,
            error=worst,
            tolerance=tolerance.probability,
            mismatches=tuple(mismatches),
        )


def floating(frame: Any) -> Any:
    """Casts a frame to float; a named function so the pipeline can pickle.

    Args:
        frame: Array-like data.

    Returns:
        A data frame of floats, NaN where a value is not numeric.
    """
    return pandas.DataFrame(frame).apply(pandas.to_numeric, errors="coerce")


def objectify(frame: Any) -> Any:
    """Casts a frame to object; a named function so the pipeline can pickle.

    Args:
        frame: Array-like data.

    Returns:
        A data frame with object dtype.
    """
    return pandas.DataFrame(frame).astype(object)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Model:
    """The hand-written reference model.

    Attributes:
        spec: The model specification: numeric columns, categorical columns
            (only the first is used), its two categories, medians, means,
            scales, coefficients, intercept, classes, target and model name
            and version.
    """

    spec: dict[str, Any]

    def assemble(self) -> ColumnTransformer:
        """Returns the unfitted preprocessing of the hand-written model.

        Numeric columns are cast to float, median-imputed and scaled;
        categorical columns are cast to object, their missing values filled
        with `MISSING_CATEGORY`, and one-hot encoded.

        Returns:
            The column transformer, structured like a trained one.
        """
        return ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("cast", FunctionTransformer(floating)),
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    list(self.spec["numeric"]),
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("cast", FunctionTransformer(objectify)),
                            (
                                "impute",
                                SimpleImputer(
                                    strategy="constant",
                                    fill_value=MISSING_CATEGORY,
                                ),
                            ),
                            (
                                "encode",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    list(self.spec["categorical"]),
                ),
            ]
        )

    def handwrite(self) -> bundle.Bundle:
        """Builds the hand-written model as a bundle.

        The pipeline has the structure of a trained one (median imputation,
        scaling, one-hot encoding, logistic regression). It is fitted on two
        rows only to create its objects; every learned number is then
        overwritten with the value from `spec`.

        Returns:
            The bundle holding the hand-written pipeline.

        Raises:
            ArtifactError: If `spec` lists more than two categories. The
                encoder is fitted on the first two only, so its categories
                then differ from the sorted list in `spec`.
        """
        spec = self.spec
        numeric = list(spec["numeric"])
        categorical = list(spec["categorical"])
        categories = list(spec["categories"])
        frame = pandas.DataFrame(
            {
                **{name: [0.0, 1.0] for name in numeric},
                categorical[0]: categories[:2],
            }
        )
        prep = self.assemble()
        pipeline = Pipeline([("prep", prep), ("model", LogisticRegression())])
        pipeline.fit(frame, [0, 1])
        steps = prep.named_transformers_["numeric"]
        steps["impute"].statistics_ = numpy.array(
            [spec["median"][name] for name in numeric]
        )
        scaler = steps["scale"]
        scaler.mean_ = numpy.array([spec["mean"][name] for name in numeric])
        scaler.scale_ = numpy.array([spec["scale"][name] for name in numeric])
        scaler.var_ = scaler.scale_**2
        encoder = prep.named_transformers_["categorical"]["encode"]
        if [str(item) for item in encoder.categories_[0]] != sorted(categories):
            logger.debug("refused reference categories that are not sorted")
            raise errors.ArtifactError("reference categories must be sorted")
        weights = [spec["coefficients"][name] for name in numeric]
        weights += [
            spec["coefficients"][f"{categorical[0]}={item}"]
            for item in sorted(categories)
        ]
        model = pipeline.named_steps["model"]
        model.coef_ = numpy.array([weights])
        model.intercept_ = numpy.array([spec["intercept"]])
        model.classes_ = numpy.array(spec["classes"])
        plan = data.Blueprint(
            numeric=tuple(numeric), categorical=tuple(categorical)
        )
        return bundle.Bundle.create(
            pipeline,
            plan,
            frame,
            spec["target"],
            "binary_classification",
            "roc_auc",
            spec["model_name"],
            model_version=spec["model_version"],
        )

    def expect(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Computes labels and probabilities in closed form with numpy only.

        Args:
            records: Input records; a missing numeric value is replaced by
                the median, and an unknown category adds nothing.

        Returns:
            The `classes`, the predicted `labels` (1 when the probability
            exceeds 0.5) and the `probability_of_class_1` per record.
        """
        spec = self.spec
        numeric = list(spec["numeric"])
        category = spec["categorical"][0]
        categories = sorted(spec["categories"])
        probabilities = []
        for record in records:
            logit = float(spec["intercept"])
            for name in numeric:
                raw = record.get(name)
                value = spec["median"][name] if raw is None else float(raw)
                z = (value - spec["mean"][name]) / spec["scale"][name]
                logit += spec["coefficients"][name] * z
            chosen = record.get(category)
            if chosen in categories:
                logit += spec["coefficients"][f"{category}={chosen}"]
            probabilities.append(1.0 / (1.0 + float(numpy.exp(-logit))))
        return {
            "classes": list(spec["classes"]),
            "labels": [
                int(p > POSITIVE_CLASS_THRESHOLD) for p in probabilities
            ],
            "probability_of_class_1": probabilities,
        }
