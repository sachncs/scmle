"""The registered coverage claim, tested on the sealed rows `C`.

A charter whose `uncertainty` block asks for it (format 11,
`confirmatory`) turns the coverage claim into a registered claim
of the ledger, next to the baseline and causal claims. It is about one served
interval or set, named before any row is read: the `residual` interval for a
regression bundle, the pooled prediction set for a classification bundle, at
`conformal.DEFAULT_COVERAGE`. The registration hashes that choice, the
tolerance, the test level and the hash of `coverage_claim.json` (the claim
fixed before the final test rows), so the claim is frozen before `C` opens.

`C` is opened once, by the ledger, after the model and its calibration are
frozen. The claim holds if coverage is at least `level - tolerance`: a
one-sided exact binomial test of "coverage is at most `level - tolerance`"
on the covered count. It is `confirmed` when that test rejects at `ALPHA`
(equivalently, the exact one-sided Clopper-Pearson lower limit exceeds
`level - tolerance`) and `unverified` otherwise, with the numbers reported
either way. Nothing is retuned after the rows are seen. The other methods
and levels of the bundle are reported on the same rows as description; they
carry no status.

`ALPHA` is fixed here and is not drawn from the charter's error budget: one
test of one claim is registered. The rows of `C` must be exchangeable with
the calibration rows for the guarantee to mean anything; the report says so
and the status makes no claim about that.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

import numpy
import pandas
from scipy import stats

from scmle.assurance import coverage_run
from scmle.assurance.ledger import confirm
from scmle.contracts import signing
from scmle.contracts import tasks
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import exchangeability
from scmle.evaluation import task_gate

logger = logging.getLogger(__name__)

KIND = "coverage"
CLAIM_ID = "coverage_nominal"
DOCUMENT = "coverage_confirmation.json"
ALPHA = 0.05
CONFIRMED = "confirmed"
UNVERIFIED = "unverified"
NOTE = (
    "the claim is exact for exchangeable rows; the status does not test "
    "exchangeability between the calibration rows and the confirmation rows"
)
LEVELS = (0.5, 0.8, 0.9, 0.95)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Choice:
    """The one served interval or set the claim is about.

    Attributes:
        method: `residual` for interval tasks, `pooled` for set tasks.
        level: The nominal coverage level.
        tolerance: Slack below the level that still counts as met.
        alpha: The test level.
    """

    method: str
    level: float
    tolerance: float
    alpha: float = ALPHA

    @classmethod
    def principal(cls, task: str) -> "Choice | None":
        """The choice fixed by the task type, or None.

        Args:
            task: The task type value.

        Returns:
            The primary method of the task's family at
            `conformal.DEFAULT_COVERAGE`, `coverage.DEFAULT_TOLERANCE` and
            `ALPHA`; None for a task that serves no interval or set.
        """
        served = coverage_run.Served.find(task)
        if served is None:
            return None
        return cls(
            method=served.primary,
            level=conformal.DEFAULT_COVERAGE,
            tolerance=coverage.DEFAULT_TOLERANCE,
            alpha=ALPHA,
        )

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Choice":
        """Rebuilds a choice from its stored record.

        Args:
            record: The stored `primary` mapping.

        Returns:
            The choice.

        Raises:
            TypeError: If the record lacks a field or holds an unknown one.
        """
        return cls(**record)

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of `method`, `level`, `tolerance` and `alpha`.
        """
        return dataclasses.asdict(self)

    @property
    def floor(self) -> float:
        """The coverage the claim must exceed: `level - tolerance`."""
        return float(self.level) - float(self.tolerance)

    def prefreeze(self, digest: str) -> dict[str, Any]:
        """What is frozen before `C` opens.

        Args:
            digest: Hash of `coverage_claim.json`.

        Returns:
            The claim hash, the primary choice and the decision rule in words.
        """
        return {
            "coverage_claim_sha256": digest,
            "primary": self.encode(),
            "rule": "one-sided exact binomial test that coverage is at least "
            "level - tolerance, at ALPHA, on the one opening of C",
        }

    def registration(self, digest: str) -> confirm.Commitment:
        """The ledger registration of the claim.

        Args:
            digest: Hash of `coverage_claim.json`.

        Returns:
            The registered claim, whose statement names the method, level and
            floor `level - tolerance` and whose digest covers the frozen body.
        """
        return confirm.Commitment(
            identifier=CLAIM_ID,
            kind=KIND,
            statement=(
                f"the {self.method} interval or set at level "
                f"{self.level:g} covers at least {self.floor:g} of the rows "
                "of C"
            ),
            sha256=signing.Signer.digest(self.prefreeze(digest)),
        )

    @staticmethod
    def shortfall(covered: int, rows: int, floor: float) -> float:
        """One-sided exact p-value of "coverage is at most `floor`".

        Small values say the coverage is above the floor.

        Args:
            covered: Number of rows inside their interval or set.
            rows: Number of rows scored.
            floor: The coverage level the null hypothesis assumes at most.

        Returns:
            The probability of at least `covered` hits in `rows` trials at
            rate `floor`; 1.0 when `rows` is zero.
        """
        if rows == 0:
            return 1.0
        return float(stats.binom.sf(covered - 1, rows, floor))

    def decide(self, covered: int, rows: int) -> dict[str, Any]:
        """The test and its status for a covered count.

        Args:
            covered: Number of rows inside their interval or set.
            rows: Number of rows scored.

        Returns:
            The counts, observed coverage (None without rows), floor, p-value,
            one-sided lower limit, the choice's `alpha` and the status:
            `confirmed` when the p-value is at most `alpha`, otherwise
            `unverified`.
        """
        floor, alpha = self.floor, float(self.alpha)
        tail = self.shortfall(covered, rows, floor)
        lower = (
            coverage.Binomial(covered=covered, rows=rows).interval(
                level=1.0 - 2.0 * alpha
            )[0]
            if rows
            else 0.0
        )
        return {
            "rows": rows,
            "covered": covered,
            "coverage": covered / rows if rows else None,
            "floor": floor,
            "p_value": tail,
            "one_sided_lower_limit": lower,
            "alpha": alpha,
            "status": CONFIRMED if tail <= alpha else UNVERIFIED,
        }

    def held(
        self, bundle: Any, features: pandas.DataFrame, target: Any
    ) -> numpy.ndarray:
        """Whether the primary interval or set holds, per released row.

        Args:
            bundle: The frozen bundle that serves intervals and sets.
            features: Features of the released rows.
            target: True values (regression) or labels (classification).

        Returns:
            A boolean array: True where the value lies in the interval, or the
            label is in the pooled prediction set.
        """
        return coverage_run.Served.serving(self.method).held(
            bundle, features, target, float(self.level)
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Confirmation:
    """The registered coverage claim of one frozen bundle, ready to test on C.

    Attributes:
        bundle: The frozen bundle, calibration included.
        choice: The primary choice.
        digest: Hash of `coverage_claim.json`.
        task: The task type value.
    """

    bundle: Any
    choice: Choice
    digest: str
    task: str = "regression"

    @classmethod
    def rig(cls, bundle: Any, task: str, digest: str) -> confirm.Docket | None:
        """The runner of the registered claim, or None when there is none.

        There is none when the task type has no served interval or set, or
        the bundle holds no calibration.

        Args:
            bundle: The frozen bundle, calibration included.
            task: The task value.
            digest: Hash of `coverage_claim.json`.

        Returns:
            A runner holding the registration and the evaluation of `C`, or
            None.
        """
        choice = Choice.principal(task)
        if choice is None or bundle.conformal is None:
            logger.info("no coverage claim on C for task %s", task)
            return None
        confirmation = cls(
            bundle=bundle, choice=choice, digest=digest, task=task
        )
        return confirm.Docket(
            registered=(choice.registration(digest),), run=confirmation.run
        )

    def run(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> confirm.Output:
        """Evaluates the claim on the one released frame of `C`.

        Args:
            features: Features of the released rows of `C`.
            target: True values or labels of those rows.

        Returns:
            The claim's status and its `coverage_confirmation.json`.
        """
        document = self.assess(features, target)
        return confirm.Output(
            statuses={CLAIM_ID: str(document["status"])},
            documents={DOCUMENT: document},
        )

    def assess(self, features: pandas.DataFrame, target: Any) -> dict[str, Any]:
        """`coverage_confirmation.json` for the released rows of `C`.

        The task type's gate (`task_gate_status.json`) caps the status: a type
        that has not passed its gate is reported `unverified` whatever the
        test says, and the document records the gate and whether the cap
        applied.

        Args:
            features: Features of the released rows of `C`.
            target: True values or labels of those rows.

        Returns:
            The document: the claim identity, the tested result with its
            status after the cap, the task gate, and a description of the
            other methods and levels and of exchangeability on the same rows.
        """
        inside = self.choice.held(self.bundle, features, target)
        result = self.choice.decide(int(inside.sum()), len(inside))
        tested = result["status"]
        result["status"] = self.cap(self.task, tested)
        logger.info(
            "coverage claim on C: tested %s, reported %s",
            tested,
            result["status"],
        )
        others = coverage_run.Served.calibrated(self.bundle).measure(
            self.bundle, features, target, LEVELS
        )
        return {
            "schema_version": 1,
            "claim_id": CLAIM_ID,
            "coverage_claim_sha256": self.digest,
            "primary": self.choice.encode(),
            **result,
            "task_gate": {
                "task": self.task,
                "gate": task_gate.Gate.load().status(tasks.Task(self.task)),
                "capped": result["status"] != tested,
            },
            "rows_read": "once, by the ledger's opening of C",
            "note": NOTE,
            "described_on_the_same_rows": {
                "note": "description only; these carry no status",
                "methods": others,
                "exchangeability": exchangeability.Exchangeability(
                    bundle=self.bundle, features=features, target=target
                ).describe(),
            },
        }

    @staticmethod
    def cap(task: str, status: str) -> str:
        """The status after the task type's gate (`task_gate.Gate.cap`).

        A task type that has not passed its measured gate cannot carry a
        `confirmed` status; the cap never raises a status.

        Args:
            task: The task type value.
            status: The status from the coverage test.

        Returns:
            `status` unchanged unless it is `confirmed`; a `confirmed` status
            stays so if the task type passed its gate and becomes
            `unverified` otherwise.
        """
        if status != CONFIRMED:
            return status
        return task_gate.Gate.load().cap(tasks.Task(task), status)

    @staticmethod
    def abstain(reason: str) -> dict[str, Any]:
        """The document of a claim that `C` could not test.

        Args:
            reason: Why the claim was not evaluated.

        Returns:
            A document with the not-evaluated status and the reason.
        """
        return {
            "schema_version": 1,
            "claim_id": CLAIM_ID,
            "status": confirm.NOT_EVALUATED,
            "reasons": [reason],
        }
