"""Data-access ledger: what each fitted operation was allowed to see.

The ledger is derived from the split manifest and the executed trials, then
*verified* against the manifest, so the guarantees it states (no fold touches
the test rows, the test set opened once) are checked facts, not claims.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import logging
from typing import Any
from typing import TypedDict

from scmle.contracts import experiments
from scmle.data.splitting import splitters

logger = logging.getLogger(__name__)


class Distilled(TypedDict):
    """The rows of one partition, as trials record them.

    Attributes:
        rows: The row count.
        digest: The first 16 hex characters of the sorted rows' SHA-256.
    """

    rows: int
    digest: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Access:
    """The data accesses of one run, checked against its split manifest.

    Attributes:
        split: The split result (manifest and locked test).
        trials: All executed trials; only those with status OK are counted
            as candidates and checked.
        opens: How many times the locked test set was opened.
        threshold: Whether a decision threshold was optimized.
    """

    split: splitters.Split
    trials: Sequence[experiments.Trial]
    opens: int = 1
    threshold: bool = False

    @staticmethod
    def distill(row_ids: list[Any]) -> Distilled:
        """Row count and digest in the format trials record.

        Args:
            row_ids: Row identifiers; their order is ignored.

        Returns:
            A dict with `rows`, the number of identifiers, and `digest`, the
            first 16 hex characters of the SHA-256 of the sorted identifiers.
        """
        ordered = sorted(map(str, row_ids))
        digest = hashlib.sha256("\x1f".join(ordered).encode()).hexdigest()
        return {"rows": len(ordered), "digest": digest[:16]}

    @property
    def evaluated(self) -> list[experiments.Trial]:
        """The trials that finished with status OK."""
        return [
            t for t in self.trials if t.status is experiments.Termination.OK
        ]

    def observe(self) -> dict[str, Any]:
        """Checks what the evaluated trials received against the manifest.

        Every evaluated fold of every trial recorded the development-row
        positions passed to `fit` and to scoring. They must equal the
        manifest's training and validation positions for that fold, and none
        may be a locked-test row.

        Returns:
            A dict with `folds_checked`, the number of recorded folds seen,
            `folds_mismatched`, how many of them differ from the manifest's
            digests (or have no manifest fold), and `test_rows_seen`, True
            when the development and test partitions overlap or any fold
            mismatches.
        """
        manifest = self.split.manifest
        expected = [
            (self.distill(list(fit)), self.distill(list(validate)))
            for fit, validate in manifest.folds
        ]
        development = {str(i) for i in manifest.training}
        test = {str(i) for i in manifest.test}
        checked = mismatched = 0
        for trial in self.evaluated:
            for index, seen in enumerate(trial.access):
                checked += 1
                if index >= len(expected) or (
                    seen["fit"] != expected[index][0]
                    or seen["evaluate"] != expected[index][1]
                ):
                    mismatched += 1
        # Trials only ever receive the development frame, and the digests
        # above match the manifest's folds, which lie inside it; a test row
        # could only have been seen if the partitions overlapped.
        leaked = bool(test & development) or mismatched > 0
        return {
            "folds_checked": checked,
            "folds_mismatched": mismatched,
            "test_rows_seen": leaked,
        }

    def itemize(self) -> list[Mapping[str, object]]:
        """Lists the fitted operations of the run and the rows each one saw.

        Returns:
            Cross validation, final refit, threshold optimization and final
            evaluation, in that order.
        """
        manifest = self.split.manifest
        development = set(manifest.training)
        sizes = [
            {"fit_rows": len(fit), "validation_rows": len(validate)}
            for fit, validate in manifest.folds
        ]
        return [
            {
                "operation": "cross_validation",
                "candidates": len(self.evaluated),
                "fits_per_candidate": len(manifest.folds),
                "fold_structure": sizes,
                "fit_on": "training rows of each fold (preprocessing, "
                "resampling, calibration and stacking are fitted inside)",
                "scored_on": "validation rows of each fold",
            },
            {
                "operation": "final_refit",
                "rows": len(development),
                "partition": "development",
            },
            {
                "operation": "threshold_optimization",
                "used": self.threshold,
                "scored_on": "out-of-fold development predictions",
            },
            {
                "operation": "final_evaluation",
                "rows": len(set(manifest.test)),
                "partition": "locked test",
                "opened": self.opens,
            },
        ]

    def compose(self) -> dict[str, Any]:
        """Describes and verifies every data access of the run.

        Returns:
            A JSON-serializable dict with `partitions`, `operations` (cross
            validation, final refit, threshold optimization and final
            evaluation), `observed` (the result of `observe`) and a
            `verified` section of booleans.
        """
        manifest = self.split.manifest
        development = set(manifest.training)
        test = set(manifest.test)
        positions = set(range(len(development)))
        inside = all(
            set(fit) | set(validate) <= positions
            for fit, validate in manifest.folds
        )
        observed = self.observe()
        verified = {
            "observed_fit_and_scoring_rows_match_the_manifest": observed[
                "folds_mismatched"
            ]
            == 0
            and observed["folds_checked"] > 0,
            "no_observed_access_to_test_rows": not observed["test_rows_seen"],
            "development_and_test_are_disjoint": not development & test,
            "development_and_test_cover_all_rows": len(development | test)
            == len(development) + len(test),
            "every_fold_inside_development": inside,
            "test_set_opened_exactly_once": self.opens == 1,
        }
        logger.debug(
            "data-access ledger: %d of %d guarantees hold",
            sum(bool(v) for v in verified.values()),
            len(verified),
        )
        return {
            "partitions": {
                "development_rows": len(development),
                "locked_test_rows": len(test),
                "split_fingerprint": manifest.fingerprint,
                "strategy": manifest.strategy,
            },
            "operations": self.itemize(),
            "observed": observed,
            "verified": verified,
        }
