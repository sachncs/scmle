"""Input checks, missing-value handling and input fingerprints."""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
import logging
from typing import Any
from typing import TYPE_CHECKING

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import MATRIX_NDIM
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import MissingPolicy
from scmle.evaluation.parameter_estimation.declaration import (
    SMALL_CLUSTER_COUNT,
)

if TYPE_CHECKING:
    from scmle.evaluation.parameter_estimation.method import Method

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sample:
    """The checked rows an estimator fits, with their provenance.

    Attributes:
        estimand: The scientific estimand the rows measure.
        matrix: Feature matrix of the kept rows.
        values: Outcome vector of the kept rows.
        clusters: Cluster labels of the kept rows, or None.
        design: The kept feature rows behind an intercept column.
        received: Number of rows supplied.
        dropped: Number of rows the missing-value policy removed.
        fingerprint: SHA-256 hex digest of the raw inputs.
    """

    estimand: Estimand
    matrix: numpy.ndarray
    values: numpy.ndarray
    clusters: numpy.ndarray | None
    design: numpy.ndarray
    received: int
    dropped: int
    fingerprint: str

    @classmethod
    def ingest(
        cls,
        features: Any,
        outcome: Any,
        estimand: Estimand,
        method: "Method",
        clusters: Sequence[Any] | None,
    ) -> "Sample":
        """Checks the raw inputs, fingerprints them and keeps the usable rows.

        Args:
            features: Numeric matrix with one column per estimand feature.
            outcome: Numeric response.
            estimand: Scientific definition and identification assumptions.
            method: The estimator, whose checks the inputs must pass.
            clusters: Optional cluster labels, one per input row.

        Returns:
            The kept rows with their design, counts and fingerprint.

        Raises:
            ValueError: If the outcome is not one-dimensional; the matrix,
                cluster, policy and missing-row checks raise their own errors.
        """
        matrix = numpy.asarray(features, dtype=float)
        values = numpy.asarray(outcome, dtype=float)
        cls.check(matrix, len(estimand.features), "features")
        if values.ndim != 1:
            raise errors.InputError("outcome must have shape (rows,)")
        labels = cls.validate(clusters, len(values))
        fingerprint = cls.imprint(matrix, values, labels)
        received = matrix.shape[0]
        method.admit(matrix, values, labels, estimand)
        matrix, values, kept, dropped = cls.prepare(
            matrix, values, method.policy.missing, labels
        )
        method.screen(matrix, values, clusters)
        logger.debug("sample kept %d of %d rows", len(values), received)
        return cls(
            estimand=estimand,
            matrix=matrix,
            values=values,
            clusters=kept if labels is not None else None,
            design=numpy.column_stack((numpy.ones(matrix.shape[0]), matrix)),
            received=int(received),
            dropped=int(dropped),
            fingerprint=fingerprint,
        )

    @classmethod
    def imprint(
        cls,
        features: Any,
        outcome: Any,
        clusters: Any | None = None,
    ) -> str:
        """Returns a deterministic fingerprint of the estimator's raw inputs.

        Numeric values are hashed after the same float conversion used by
        the estimator. Cluster labels retain their value types and row order.
        The fingerprint covers inputs before missing-row filtering so it can
        identify the complete evidence source independently of the fitted
        result.

        Args:
            features: Feature matrix, converted to float.
            outcome: Response values, flattened after conversion to float.
            clusters: Optional cluster labels, hashed as objects.

        Returns:
            The SHA-256 hex digest over the shape, dtype and values of each
            input.
        """
        matrix = numpy.asarray(features, dtype=float)
        values = numpy.asarray(outcome, dtype=float).reshape(-1)
        digest = hashlib.sha256()
        cls.absorb(digest, "features", matrix)
        cls.absorb(digest, "outcome", values)
        if clusters is None:
            digest.update(b"clusters:none")
        else:
            cluster_values = numpy.asarray(clusters, dtype=object)
            cls.absorb(digest, "clusters", cluster_values)
        return digest.hexdigest()

    @staticmethod
    def absorb(digest: Any, name: str, values: numpy.ndarray) -> None:
        """Adds one shape-, dtype-, and value-bound input to a digest.

        Args:
            digest: Hash object updated in place.
            name: Label bound into the descriptor of this input.
            values: Array whose shape, dtype and contents are hashed.
        """
        array = numpy.asarray(values)
        descriptor = json.dumps(
            {
                "name": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        if array.dtype.kind in "biufc":
            canonical = numpy.ascontiguousarray(
                array.astype(array.dtype.newbyteorder("<"), copy=False)
            )
            values_bytes = canonical.tobytes()
        else:
            value_hashes = pandas.util.hash_pandas_object(
                pandas.Series(array.reshape(-1)), index=False
            ).to_numpy(dtype="<u8")
            type_names = [
                f"{type(value).__module__}.{type(value).__qualname__}"
                for value in array.reshape(-1).tolist()
            ]
            values_bytes = json.dumps(
                {
                    "types": type_names,
                    "hashes": value_hashes.tolist(),
                },
                separators=(",", ":"),
            ).encode("utf-8")
        digest.update(len(values_bytes).to_bytes(8, "big"))
        digest.update(values_bytes)

    @staticmethod
    def check(matrix: numpy.ndarray, columns: int, name: str) -> None:
        """Validates a numeric two-dimensional matrix.

        Args:
            matrix: Matrix to check.
            columns: Required number of columns.
            name: Matrix name used in the error message.

        Raises:
            ValueError: If the matrix is not two-dimensional with `columns`
                columns, or does not have more rows than `columns`.
        """
        if matrix.ndim != MATRIX_NDIM or matrix.shape[1] != columns:
            raise errors.InputError(f"{name} must have shape (rows, {columns})")
        if matrix.shape[0] <= columns:
            raise errors.InputError(
                "estimation needs more rows than parameters"
            )

    @staticmethod
    def validate(
        clusters: Sequence[Any] | None, rows: int
    ) -> numpy.ndarray | None:
        """Validates cluster-label shape before missingness processing.

        Args:
            clusters: Cluster labels, or None when the data are not clustered.
            rows: Number of rows the labels must cover.

        Returns:
            The labels as a one-dimensional object array, or None when
            `clusters` is None.

        Raises:
            ValueError: If the labels are not one-dimensional or their length
                differs from `rows`.
        """
        if clusters is None:
            return None
        cluster_values = numpy.asarray(clusters, dtype=object)
        if cluster_values.ndim != 1:
            raise errors.InputError("clusters must have shape (rows,)")
        if len(cluster_values) != rows:
            raise errors.InputError(
                "clusters must have the same row count as outcome"
            )
        return cluster_values

    @staticmethod
    def prepare(
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        missing: MissingPolicy,
        clusters: Any | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray | None, int]:
        """Applies the declared missingness policy, keeping labels aligned.

        Args:
            matrix: Feature matrix.
            values: Outcome vector.
            missing: ``reject`` raises when any row is incomplete;
                ``complete_case`` drops incomplete rows.
            clusters: Optional cluster labels, one per row.

        Returns:
            The kept feature rows, the kept outcomes, the kept cluster
            labels (None when `clusters` is None) and the number of rows
            dropped.  A row is dropped when any feature or the outcome is not
            finite or its cluster label is missing.

        Raises:
            ValueError: If cluster labels are not scalar, if rows are incomplete
                and the policy is ``reject``, or if no more than the number of
                columns plus one complete rows remain.
        """
        valid = numpy.isfinite(matrix).all(axis=1) & numpy.isfinite(values)
        if clusters is not None:
            cluster_array = numpy.asarray(clusters, dtype=object)
            cluster_missing = numpy.asarray(pandas.isna(cluster_array))
            if cluster_missing.ndim != 1:
                raise errors.InputError("cluster labels must be scalar values")
            valid &= ~cluster_missing.astype(bool)
        else:
            cluster_array = None
        dropped = int((~valid).sum())
        if dropped and missing == "reject":
            raise errors.InputError(
                "missing or non-finite values require an explicit policy"
            )
        if valid.sum() <= matrix.shape[1] + 1:
            raise errors.InputError(
                "complete rows are insufficient for estimation"
            )
        kept_clusters = None
        if cluster_array is not None:
            kept_clusters = cluster_array[valid]
        return matrix[valid], values[valid], kept_clusters, dropped

    @staticmethod
    def clustering(
        clusters: numpy.ndarray | None,
    ) -> dict[str, Any]:
        """Returns explicit sampling-unit diagnostics for clustered covariance.

        Args:
            clusters: Cluster label of each row, or None.

        Returns:
            A dictionary with the method name, cluster count, cluster sizes in
            first-appearance order, smallest and largest size, fraction of
            singleton clusters, the sampling-unit declaration, and
            ``small_cluster_caution``, True when there are fewer than 30
            clusters.

        Raises:
            ValueError: If `clusters` is None, the labels are not hashable, or
                there are fewer than two clusters.
        """
        if clusters is None:
            raise errors.InputError(
                "cluster labels are required for cluster diagnostics"
            )
        try:
            labels = tuple(dict.fromkeys(clusters.tolist()))
        except TypeError as error:
            raise errors.InputError(
                "cluster labels must be hashable scalar values"
            ) from error
        if len(labels) < MIN_CLUSTERS:
            raise errors.InputError(
                "clustered covariance needs at least two clusters"
            )
        sizes = [int(numpy.sum(clusters == label)) for label in labels]
        return {
            "method": "finite_sample_cluster_robust_sandwich",
            "cluster_count": len(labels),
            "cluster_sizes": sizes,
            "minimum_cluster_size": min(sizes),
            "maximum_cluster_size": max(sizes),
            "singleton_cluster_fraction": float(
                numpy.mean(numpy.asarray(sizes) == 1)
            ),
            "independent_sampling_unit": "declared_cluster_label",
            "small_cluster_caution": len(labels) < SMALL_CLUSTER_COUNT,
        }
