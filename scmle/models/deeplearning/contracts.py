"""Explicit lifecycle contracts for the supported PyTorch model families.

The contracts in this module are deliberately narrower than a general
multimodal foundation-model API.  They describe exactly what the current
worker-backed implementations can prove: finite, dense, two-dimensional
numeric tabular input; local library inference; and feature-level attribution
for the same numeric representation seen by the model.
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
from scipy import sparse

from scmle.contracts import capabilities
from scmle.contracts import errors

logger = logging.getLogger(__name__)

ATTRIBUTION_MATRIX_RANK = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Checkpoint:
    """Serialization boundary for a fitted model family.

    Attributes:
        format: Identifier of the checkpoint format.
        version: Positive version of the checkpoint schema.
        trusted: Whether checkpoints may only be loaded from
            trusted local storage.
        replace: Whether saving replaces the file atomically.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    format: str
    version: int
    trusted: bool
    replace: bool

    def __post_init__(self) -> None:
        """Validates the checkpoint declaration.

        Raises:
            ValueError: If the format is blank or the schema version is below 1.
        """
        if not self.format.strip():
            raise errors.InputError("checkpoint format must not be empty")
        if self.version < 1:
            raise errors.InputError(
                "checkpoint schema version must be positive"
            )

    def encode(self) -> dict[str, object]:
        """Returns a stable JSON-compatible description."""
        return {
            "format": self.format,
            "schema_version": self.version,
            "trusted": self.trusted,
            "atomic": self.replace,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Contract:
    """Input and output behavior promised by a model family.

    Attributes:
        modality: Input modality the family accepts.
        rank: Number of dimensions of the input array.
        dtype: Name of the dtype the input is converted to.
        methods: Inference methods offered, sorted and de-duplicated.
        output: Description of what the methods return.
        deterministic: Whether repeated inference gives identical output.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    modality: capabilities.Modality
    rank: int
    dtype: str
    methods: tuple[str, ...]
    output: str
    deterministic: bool

    def __post_init__(self) -> None:
        """Validates the inference declaration.

        Raises:
            ValueError: If the input rank is below 1, the dtype or output is
                blank, or no method (or a blank method) is declared.
        """
        if self.rank < 1:
            raise errors.InputError("inference input rank must be positive")
        if not self.dtype.strip() or not self.output.strip():
            raise errors.InputError(
                "inference dtype and output must not be empty"
            )
        if not self.methods or any(
            not method.strip() for method in self.methods
        ):
            raise errors.InputError(
                "inference must declare at least one method"
            )
        object.__setattr__(self, "methods", tuple(sorted(set(self.methods))))

    def encode(self) -> dict[str, object]:
        """Returns a stable JSON-compatible description."""
        return {
            "modality": self.modality.value,
            "rank": self.rank,
            "dtype": self.dtype,
            "methods": list(self.methods),
            "output": self.output,
            "deterministic": self.deterministic,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explainability:
    """Local explanation behavior promised by a model family.

    Attributes:
        method: Name of the attribution method.
        scope: Scope of the explanation, for example `local`.
        output: Description of what an explanation contains.
        limitations: Caveats of the method, sorted and de-duplicated.
    """

    method: str
    scope: str
    output: str
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the explanation declaration.

        Raises:
            ValueError: If the method, scope or output is blank, or any
                limitation is blank.
        """
        if not self.method.strip() or not self.scope.strip():
            raise errors.InputError(
                "explanation method and scope must not be empty"
            )
        if not self.output.strip():
            raise errors.InputError("explanation output must not be empty")
        if any(not item.strip() for item in self.limitations):
            raise errors.InputError("explanation limitations must not be empty")
        object.__setattr__(
            self, "limitations", tuple(sorted(set(self.limitations)))
        )

    def encode(self) -> dict[str, object]:
        """Returns a stable JSON-compatible description."""
        return {
            "method": self.method,
            "scope": self.scope,
            "output": self.output,
            "limitations": list(self.limitations),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Contribution:
    """Feature-level attribution returned by a fitted tabular model.

    Attributes:
        values: Attribution matrix of shape `(n_rows, feature_count)`, stored
            as float64.
        method: Name of the attribution method.
        target: What the attribution is taken with respect to.
        features: Number of input features, equal to the column count.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    values: numpy.ndarray
    method: str
    target: str
    features: int

    def __post_init__(self) -> None:
        """Validates the returned attribution matrix.

        Raises:
            ValueError: If `values` is not two-dimensional, its column count
                differs from `features`, it contains non-finite numbers, or
                the method or target is blank.
        """
        values = numpy.asarray(self.values, dtype=numpy.float64)
        if values.ndim != ATTRIBUTION_MATRIX_RANK:
            raise errors.InputError(
                "explanation values must be a two-dimensional matrix"
            )
        if values.shape[1] != self.features:
            raise errors.InputError(
                "explanation feature count does not match values"
            )
        if not numpy.isfinite(values).all():
            raise errors.InputError("explanation values must be finite")
        if not self.method.strip() or not self.target.strip():
            raise errors.InputError(
                "explanation method and target must not be empty"
            )
        object.__setattr__(self, "values", values)

    def encode(self) -> dict[str, object]:
        """Returns JSON-compatible metadata without silently losing values."""
        return {
            "method": self.method,
            "target": self.target,
            "features": self.features,
            "row_count": int(self.values.shape[0]),
            "values": self.values.tolist(),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Boundary:
    """Reusable capability boundary for one deep-learning model family.

    Attributes:
        family: Name of the model family.
        status: Support status of the family.
        modalities: Modalities the family accepts, sorted by value.
        extras: Optional install extras the family needs.
        checkpoint: Serialization contract.
        inference: Input and output contract.
        explanation: Explanation contract, or None when the family offers no
            explanations.
        limitations: Caveats of the family, sorted and de-duplicated.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    family: str
    status: capabilities.Status
    modalities: tuple[capabilities.Modality, ...]
    extras: tuple[str, ...]
    checkpoint: Checkpoint
    inference: Contract
    explanation: Explainability | None
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates and canonicalizes the family declaration.

        Raises:
            ValueError: If the family name is blank, no modality is declared, or
                an extra or limitation is blank.
            TypeError: If a modality is not a `Modality` value.
        """
        if not self.family.strip():
            raise errors.InputError("model family must not be empty")
        if not self.modalities:
            raise errors.InputError("model family must declare a modality")
        if any(
            not isinstance(item, capabilities.Modality)
            for item in self.modalities
        ):
            raise errors.KindError(
                "model family modalities must use Modality values"
            )
        if any(not item.strip() for item in self.extras):
            raise errors.InputError("required extras must not be empty")
        if any(not item.strip() for item in self.limitations):
            raise errors.InputError(
                "model family limitations must not be empty"
            )
        object.__setattr__(
            self,
            "modalities",
            tuple(sorted(set(self.modalities), key=lambda item: item.value)),
        )
        object.__setattr__(self, "extras", tuple(sorted(set(self.extras))))
        object.__setattr__(
            self, "limitations", tuple(sorted(set(self.limitations)))
        )

    @classmethod
    def resolve(cls, architecture: str) -> "Boundary":
        """Resolves the explicit contract for a worker-backed architecture.

        Args:
            architecture: Architecture name, for example `ft_transformer`.

        Returns:
            The transformer contract for `ft_transformer`, otherwise the
            generic tabular PyTorch contract.
        """
        if architecture == "ft_transformer":
            return TABULAR_TRANSFORMER_CONTRACT
        return TABULAR_TORCH_CONTRACT

    @staticmethod
    def dense(features: Any) -> numpy.ndarray:
        """Returns a float32 matrix, densifying sparse input.

        The one conversion the worker proxies and the worker engines share,
        so the rows a model is fitted on and scored on are cast alike.

        Args:
            features: Dense or sparse array-like of model inputs.

        Returns:
            Dense float32 array.
        """
        if sparse.issparse(features):
            features = features.toarray()
        return numpy.asarray(features, dtype=numpy.float32)

    def accommodates(self, modality: capabilities.Modality | str) -> bool:
        """Returns whether this family accepts the declared modality.

        Args:
            modality: A `Modality` or its string value.

        Returns:
            True if the modality is among the family's declared modalities.
        """
        value = capabilities.Modality(modality)
        return value in self.modalities

    def validate(
        self, features: Any, width: int | None = None
    ) -> numpy.ndarray:
        """Converts and validates the numeric tabular inference boundary.

        Args:
            features: Dense or sparse array-like of model inputs.
            width: Required number of columns; None skips the check.

        Returns:
            The features as a float32 array with the declared input rank.

        Raises:
            ValueError: If the family has no tabular input contract, the input
                cannot be converted to a numeric array, its rank or width is
                wrong, or it contains non-finite values.
        """
        if not self.accommodates(capabilities.Modality.TABULAR):
            raise errors.InputError(
                f"{self.family} has no numeric tabular input contract"
            )
        try:
            if hasattr(features, "toarray"):
                features = features.toarray()
            matrix = numpy.asarray(features, dtype=numpy.float32)
        except (TypeError, ValueError) as error:
            raise errors.InputError(
                f"{self.family} requires a finite numeric 2-D matrix"
            ) from error
        if matrix.ndim != self.inference.rank:
            raise errors.InputError(
                f"{self.family} requires a {self.inference.rank}-D "
                f"numeric matrix, received {matrix.ndim}-D input"
            )
        if width is not None and matrix.shape[1] != width:
            raise errors.InputError(
                f"{self.family} expected {width} features, "
                f"received {matrix.shape[1]}"
            )
        if not numpy.isfinite(matrix).all():
            raise errors.InputError(f"{self.family} requires finite features")
        return matrix

    def encode(self) -> dict[str, object]:
        """Returns the complete declaration for evidence and diagnostics."""
        return {
            "family": self.family,
            "status": self.status.value,
            "modalities": [item.value for item in self.modalities],
            "extras": list(self.extras),
            "checkpoint": self.checkpoint.encode(),
            "inference": self.inference.encode(),
            "explanation": (
                None if self.explanation is None else self.explanation.encode()
            ),
            "limitations": list(self.limitations),
        }


TABULAR_TRANSFORMER_CONTRACT = Boundary(
    family=capabilities.Family.TRANSFORMER.value,
    status=capabilities.Status.EXPERIMENTAL,
    modalities=(capabilities.Modality.TABULAR,),
    extras=("deeplearning",),
    checkpoint=Checkpoint(
        format="scmle.tabular-transformer.v1",
        version=1,
        trusted=True,
        replace=True,
    ),
    inference=Contract(
        modality=capabilities.Modality.TABULAR,
        rank=2,
        dtype="float32",
        methods=("predict", "predict_proba"),
        output="prediction or class probability",
        deterministic=True,
    ),
    explanation=Explainability(
        method="gradient_x_input",
        scope="local",
        output="one signed attribution per numeric input feature",
        limitations=(
            "attributions are local sensitivity scores, not causal effects",
            "feature names and preprocessing semantics are caller-owned",
        ),
    ),
    limitations=(
        "numeric tabular input only",
        "experimental opt-in only",
        "library inference only",
        "not a text, image, audio, video, or multimodal transformer",
    ),
)


TABULAR_JEPA_CONTRACT = Boundary(
    family=capabilities.Family.JEPA.value,
    status=capabilities.Status.EXPERIMENTAL,
    modalities=(capabilities.Modality.TABULAR,),
    extras=("deeplearning",),
    checkpoint=Checkpoint(
        format="scmle.tabular-jepa.v2",
        version=1,
        trusted=True,
        replace=True,
    ),
    inference=Contract(
        modality=capabilities.Modality.TABULAR,
        rank=2,
        dtype="float32",
        methods=("transform", "encode"),
        output="context embedding",
        deterministic=True,
    ),
    explanation=Explainability(
        method="embedding_gradient_x_input",
        scope="local",
        output="one signed sensitivity attribution per numeric input feature",
        limitations=(
            "attributions describe embedding sensitivity, not label effects",
            "feature names and preprocessing semantics are caller-owned",
        ),
    ),
    limitations=(
        "numeric tabular representation only",
        "experimental opt-in only",
        "not a pretrained or multimodal JEPA",
        "downstream uncertainty is not included in the embedding",
    ),
)


TABULAR_TORCH_CONTRACT = Boundary(
    family="deep_learning",
    status=capabilities.Status.SUPPORTED,
    modalities=(capabilities.Modality.TABULAR,),
    extras=("deeplearning",),
    checkpoint=Checkpoint(
        format="scmle.tabular-torch.v1",
        version=1,
        trusted=True,
        replace=True,
    ),
    inference=Contract(
        modality=capabilities.Modality.TABULAR,
        rank=2,
        dtype="float32",
        methods=("predict", "predict_proba"),
        output="prediction or class probability",
        deterministic=True,
    ),
    explanation=Explainability(
        method="gradient_x_input",
        scope="local",
        output="one signed attribution per numeric input feature",
        limitations=(
            "attributions are local sensitivity scores, not causal effects",
            "feature names and preprocessing semantics are caller-owned",
        ),
    ),
    limitations=("numeric tabular input only", "library inference only"),
)


__all__ = [
    "TABULAR_JEPA_CONTRACT",
    "TABULAR_TORCH_CONTRACT",
    "TABULAR_TRANSFORMER_CONTRACT",
    "Boundary",
    "Checkpoint",
    "Contract",
    "Contribution",
    "Explainability",
]
