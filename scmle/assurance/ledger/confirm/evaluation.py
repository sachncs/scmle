"""Claims and checks built from the frozen survivors, and the gates."""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import logging
from typing import Any

import pandas

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import multiplicity
from scmle.assurance.ledger.confirm import records
import scmle.assurance.ledger.ledger
from scmle.contracts import qualification
from scmle.contracts import signing
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

# The assumption every unverified exploration finding carries.
EXPLORATORY = (
    "exploration finding only; it does not change feature admission or "
    "preprocessing"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Family:
    """The survivor family of a ledger before `C` is tested: gates and claims.

    Attributes:
        ledger: The run's ledger.
    """

    ledger: scmle.assurance.ledger.ledger.Ledger

    @staticmethod
    def statement(spec: scmle.assurance.ledger.ledger.Test) -> str:
        """Writes the sentence of a claim.

        Args:
            spec: The hypothesis specification.

        Returns:
            The hypothesis name followed by the null it is evidence against.
        """
        return f"{spec.name}: evidence against '{spec.null}'"

    @property
    def survivors(self) -> scmle.assurance.ledger.ledger.Selection:
        """The frozen survivors.

        Raises:
            LedgerError: If the survivors have not been frozen.
        """
        survivors = self.ledger.remaining
        if survivors is None:
            raise scmle.assurance.ledger.ledger.LedgerError(
                "freeze the survivors first"
            )
        return survivors

    def unverified(self, identifier: str, why: str) -> qualification.Claim:
        """Builds the unverified claim of one survivor.

        Args:
            identifier: The hypothesis.
            why: Why it was not confirmed, the first of its assumptions.

        Returns:
            A claim at tier `unverified` that cites only its check on `X`.
        """
        result = self.ledger.results[identifier]
        spec = self.ledger.hypotheses[identifier].spec
        return qualification.Claim(
            identifier=identifier,
            statement=self.statement(spec),
            checks=(f"{identifier}:X",),
            adjusted_p_value=None,
            effect=result.check.effect if result.check else 0.0,
            tier=qualification.Tier.UNVERIFIED,
            assumptions=(why, EXPLORATORY),
        )

    def disclaim(self, why: str) -> tuple[qualification.Claim, ...]:
        """Builds claims for survivors that were not confirmed.

        Args:
            why: Reason, recorded in each claim's assumptions.

        Returns:
            One unverified claim per survivor, in survivor order.

        Raises:
            LedgerError: If the survivors have not been frozen.
        """
        return tuple(
            self.unverified(identifier, f"not confirmed on C: {why}")
            for identifier in self.survivors.hypotheses
        )

    def withdraw(
        self, reasons: Mapping[str, str]
    ) -> dict[str, qualification.Claim]:
        """Builds unverified claims for survivors withdrawn before `C` opened.

        Args:
            reasons: Hypothesis id to the sentence that withdrew it.

        Returns:
            Hypothesis id to an unverified claim that records the reason.
        """
        return {
            identifier: self.unverified(
                identifier,
                f"withdrawn before C was opened, not tested on C: {why}",
            )
            for identifier, why in reasons.items()
        }

    def account(self, withdrawal: records.Withdrawal) -> dict[str, Any]:
        """Builds the accounting of a withdrawal, hashed over the family left.

        Args:
            withdrawal: The withdrawal to account for; the survivors are
                frozen if they are not yet.

        Returns:
            A mapping with the survivors and their hash, the withdrawn ids
            with reasons, the remaining family and its hash, the rule and the
            guarantee statement.

        Raises:
            LedgerError: If a withdrawn id is not a frozen survivor.
        """
        survivors = self.ledger.freeze()
        unknown = sorted(set(withdrawal.reasons) - set(survivors.hypotheses))
        if unknown:
            raise scmle.assurance.ledger.ledger.LedgerError(
                f"withdrawn ids {unknown} are not frozen survivors"
            )
        family = [
            i for i in survivors.hypotheses if i not in withdrawal.reasons
        ]
        return {
            "survivors_sha256": survivors.sha256,
            "survivors": list(survivors.hypotheses),
            "withdrawn": dict(sorted(withdrawal.reasons.items())),
            "family": family,
            "family_sha256": signing.Signer.digest(
                {"survivors_sha256": survivors.sha256, "family": family}
            ),
            "rule": dict(withdrawal.rule),
            "statement": records.STAGE_TWO_STATEMENT,
        }

    def enter(
        self,
        withdrawal: records.Withdrawal | None,
        runner: records.Docket | None,
    ) -> Mapping[str, Any] | None:
        """Registers the claims, freezes the survivors, accounts a withdrawal.

        Args:
            withdrawal: Survivors an exploration-only rule removed, or None.
            runner: Claims to register in the ledger, or None.

        Returns:
            The withdrawal accounting from `account`, or None when no
            withdrawal rule ran.
        """
        if runner is not None:
            for item in runner.registered:
                self.ledger.enroll(
                    item.identifier, item.kind, item.statement, item.sha256
                )
        self.ledger.freeze()
        return None if withdrawal is None else self.account(withdrawal)

    def block(
        self, require: bool
    ) -> tuple[str, str, tuple[qualification.Claim, ...]] | None:
        """Decides why the bivariate family cannot be promoted, if it cannot.

        The gates apply in this order: no survivors, no control, control
        floor not exceeded. The survivors are frozen if they are not yet.

        Args:
            require: Whether a missing negative control blocks promotion.

        Returns:
            None when the family can be promoted, otherwise the outcome code,
            the sentence and the unverified claims.
        """
        survivors = self.ledger.freeze()
        if not survivors.hypotheses:
            return (
                records.NO_SURVIVORS,
                "no hypothesis survived exploration; C was not opened",
                (),
            )
        control = self.ledger.control
        if control is None and require:
            return (
                records.NO_CONTROL,
                "no negative control was recorded; no claim is promoted",
                self.disclaim("no negative control"),
            )
        if control is not None and not control["exceeds"]:
            return (
                records.FLOOR_NOT_EXCEEDED,
                str(control["message"]) + "; no claim is promoted",
                self.disclaim(
                    "findings do not exceed the false-discovery floor"
                ),
            )
        return None

    def screen(
        self,
        source: records.Source | None,
        record: Mapping[str, Any] | None,
        require: bool,
    ) -> tuple[str, str, tuple[qualification.Claim, ...]] | None:
        """Decides why the family cannot be promoted, with a full withdrawal.

        Args:
            source: The sealed confirmation set, or None when no `C` exists.
            record: Withdrawal accounting, or None.
            require: Whether a missing negative control blocks promotion.

        Returns:
            The outcome of `block`; when it is None and `C` exists but every
            survivor was withdrawn, the `all_withdrawn` outcome; otherwise
            None.
        """
        blocked = self.block(require)
        if source is None or blocked is not None:
            return blocked
        if record is not None and not record["family"]:
            return (
                records.ALL_WITHDRAWN,
                "every survivor was withdrawn before C; C was not opened",
                tuple(self.withdraw(record["withdrawn"]).values()),
            )
        return None

    def crash(
        self, stage: str, failure: Exception, policy: str = records.UNCONFIRMED
    ) -> tuple[str, str, tuple[qualification.Claim, ...]]:
        """Builds the `pipeline_failure` outcome of a crash after `C` opened.

        Args:
            stage: What was being done when it failed.
            failure: The exception that was caught.
            policy: Failure policy, named in the reason.

        Returns:
            The outcome code, the sentence from `Policy.phrase` and one
            unverified claim per survivor.
        """
        logger.warning("the confirmation crashed while %s", stage)
        return (
            records.PIPELINE_FAILURE,
            records.Policy(name=policy).phrase(stage, failure),
            self.disclaim("confirmation crashed"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verification:
    """The test of the frozen survivor family on the opened rows of `C`.

    Attributes:
        ledger: The ledger with frozen survivors.
    """

    ledger: scmle.assurance.ledger.ledger.Ledger

    @staticmethod
    def assumptions(
        rule: budget.Correction, size: int, withdrawn: int = 0
    ) -> tuple[str, ...]:
        """Lists the assumptions a confirmed claim depends on.

        Args:
            rule: Multiplicity rule used for the family.
            size: Number of survivors in the tested family.
            withdrawn: Number of survivors withdrawn before `C` was opened.

        Returns:
            One sentence per assumption; a sentence on the withdrawal is
            added when `withdrawn` is positive.
        """
        lines = [
            (
                f"{multiplicity.STATEMENTS[rule]} (rule {rule.value}, family "
                f"of {size} survivors fixed before C was opened)"
            ),
            (
                "rows of C are independent of rows of X (grouped split by "
                "entity, embargo for temporal data)"
            ),
            (
                "C was opened once and its rows were used only by this "
                "confirmation"
            ),
            (
                "each statistic is valid under its null on C: Spearman and "
                "Kruskal assume independent rows"
            ),
            "exploration FDR is a triage budget, not part of this guarantee",
        ]
        if withdrawn:
            lines.insert(
                1,
                f"{withdrawn} survivor(s) were withdrawn before C was opened "
                "by a rule computed from the exploration set only; the family "
                "above is the survivors that remain",
            )
        return tuple(lines)

    @staticmethod
    def encode(target: pandas.Series) -> Any:
        """Encodes the target as floats; classes are coded in sorted order.

        Args:
            target: The opened confirmation target.

        Returns:
            A float array: the values of a numeric target, or the code of
            each label otherwise (labels sorted as text), NaN where missing.
        """
        if pandas.api.types.is_numeric_dtype(target):
            return target.to_numpy(dtype=float)
        classes = sorted(target.dropna().unique(), key=str)
        codes = {label: float(i) for i, label in enumerate(classes)}
        return target.map(codes).to_numpy(dtype=float)

    def verify(
        self,
        rows: tuple[pandas.DataFrame, pandas.Series],
        rule: budget.Correction,
        alpha: Fraction,
        encode: Callable[[pandas.Series], Any],
        second: Mapping[str, Any] | None = None,
    ) -> tuple[
        tuple[qualification.Claim, ...], tuple[qualification.Check, ...]
    ]:
        """Tests the survivors on the opened rows and builds checks and claims.

        Args:
            rows: The opened rows of `C`.
            rule: Multiplicity rule.
            alpha: Confirmation level.
            encode: Target encoder.
            second: Accounting from `Family.account`; the survivors in its
                ``withdrawn`` mapping are left out of the tested family and
                get unverified claims instead.

        Returns:
            One claim per frozen survivor, in survivor order (withdrawn ones
            included), and the checks on `C`, which cover only the tested
            family.

        Raises:
            LedgerError: If the survivors have not been frozen.
        """
        family = Family(ledger=self.ledger)
        survivors = family.survivors
        features, target = rows
        withdrawn = {} if second is None else dict(second["withdrawn"])
        ids = tuple(i for i in survivors.hypotheses if i not in withdrawn)
        outcomes = self.measure(ids, features, encode(target))
        adjustment = multiplicity.Adjustment.compute(
            [o.p for o in outcomes], rule, alpha
        )
        checks = []
        claims = []
        for index, identifier in enumerate(ids):
            spec = self.ledger.hypotheses[identifier].spec
            outcome = outcomes[index]
            check = self.examine(
                identifier, index, outcome, adjustment.rejected[index]
            )
            checks.append(check)
            claims.append(
                qualification.Claim(
                    identifier=identifier,
                    statement=Family.statement(spec),
                    checks=(f"{identifier}:X", f"{identifier}:C"),
                    adjusted_p_value=adjustment.adjusted[index],
                    effect=outcome.effect,
                    tier=check.tier,
                    assumptions=self.assumptions(
                        rule, len(ids), len(withdrawn)
                    ),
                )
            )
        if withdrawn:
            known = {c.identifier: c for c in claims}
            known.update(family.withdraw(withdrawn))
            claims = [known[i] for i in survivors.hypotheses]
        return tuple(claims), tuple(checks)

    def measure(
        self, ids: Sequence[str], features: pandas.DataFrame, codes: Any
    ) -> list[bivariate.Outcome]:
        """Runs each hypothesis' registered statistic on the opened rows.

        Args:
            ids: The hypotheses of the tested family, in survivor order.
            features: The opened features of `C`; the column named by each
                specification is read, or the first column if it names none.
            codes: The encoded target of `C`.

        Returns:
            One outcome per hypothesis, in the order of `ids`.
        """
        outcomes = []
        for identifier in ids:
            spec = self.ledger.hypotheses[identifier].spec
            column = (
                features[spec.column] if spec.column else features.iloc[:, 0]
            )
            outcomes.append(
                bivariate.Statistic.named(spec.statistic).calculate(
                    column.to_numpy(dtype=float), codes, spec.direction
                )
            )
        return outcomes

    def examine(
        self,
        identifier: str,
        index: int,
        outcome: bivariate.Outcome,
        passed: bool,
    ) -> qualification.Check:
        """Builds the check on `C` of one hypothesis of the tested family.

        Args:
            identifier: The hypothesis.
            index: Its position in the tested family.
            outcome: Its statistic on `C`.
            passed: Whether the multiplicity rule rejected its null.

        Returns:
            The check, at tier `confirmed` when `passed`, otherwise
            `unverified`.
        """
        spec = self.ledger.hypotheses[identifier].spec
        return qualification.Check(
            identifier=f"{identifier}:C",
            null=spec.null,
            statistic=outcome.statistic,
            p_value=outcome.p,
            interval=None,
            effect=outcome.effect,
            n=outcome.n,
            decision=(
                qualification.Decision.WARN
                if passed
                else qualification.Decision.PASS
            ),
            subset=qualification.Subset.CONFIRMATION,
            seeds=randomness.Stream(
                seed=self.ledger.seed,
                component=f"confirm.{spec.statistic}",
                index=index,
            ).path(),
            tier=(
                qualification.Tier.CONFIRMED
                if passed
                else qualification.Tier.UNVERIFIED
            ),
        )
