"""The single opening of `C` and the confirmation row it writes.

Under the `thresholdout` failure policy the caller hands over a
`thresholdout.Session`: it is registered in the ledger like any other claim,
bound to the release before `C` opens, and run on the same single opening,
where the rows of `C` answer the session's adaptive queries through
Thresholdout (Dwork et al. 2015) within its derived tolerance and budget.
The transcript is attached to the confirmation row. The family's own test is
not repeated: a crash while testing it still leaves its claims unverified.

Refusals. A second opening of `C` (the ledger already holds its
confirmation, or another run spent the set), and evidence from rows a frozen
candidate has already seen (`Ledger.unseen`: checked on the split label and
row ids before `C` opens and on the opened rows' content before any evidence
is computed), are refused with a `LeakageError`; each refusal is logged,
written to the custody log as ``denied`` and recorded in the ledger as a
``refusal`` row.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import logging
from typing import Any

import pandas

from scmle.assurance.ledger import budget
from scmle.assurance.ledger import usage
from scmle.assurance.ledger.confirm import evaluation
from scmle.assurance.ledger.confirm import records
from scmle.assurance.ledger.confirm import thresholdout
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing

logger = logging.getLogger(__name__)

# Why a family stops before `C`: outcome code, sentence, unverified claims.
Blocked = tuple[str, str, tuple[qualification.Claim, ...]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Custody:
    """The custody log a confirmation writes its events to.

    Attributes:
        log: The custody log (`records.Log`), or None when there is none.
    """

    log: Any

    def tip(self) -> str | None:
        """Reads the hash of the custody log's last entry.

        Returns:
            The last entry's hash (read through the log's ``entries``), or
            None when the log has no entries.
        """
        entries: Sequence[dict[str, Any]] = getattr(self.log, "entries", ())
        return str(entries[-1]["hash"]) if entries else None

    def deny(self) -> None:
        """Writes a refused second confirmation to the custody log, if any."""
        if self.log is not None:
            self.log.append(
                "C",
                "denied",
                records.ACTOR,
                {"reason": "confirmation was already performed"},
            )

    def preregister(
        self,
        ledger: scmle.assurance.ledger.ledger.Ledger,
        survivors: Any,
        rule: budget.Correction,
        record: Mapping[str, Any] | None,
        registered: Sequence[records.Commitment],
    ) -> str:
        """Writes the `selection_frozen` event and hashes the claim set.

        Args:
            ledger: The ledger with frozen survivors.
            survivors: The frozen survivor set.
            rule: Multiplicity rule used.
            record: Withdrawal accounting, or None.
            registered: The registered claims.

        Returns:
            The hash of the family, combined with the registered claims when
            there are any.
        """
        family = (
            {}
            if record is None
            else {
                "family_sha256": record["family_sha256"],
                "family": len(record["family"]),
                "withdrawn": len(record["withdrawn"]),
            }
        )
        claims = (
            {"registered_claims": [i.identifier for i in registered]}
            if registered
            else {}
        )
        self.log.append(
            "C",
            "selection_frozen",
            records.ACTOR,
            {
                "survivors_sha256": survivors.sha256,
                "survivors": len(survivors.hypotheses),
                "ledger_head": ledger.head,
                "rule": rule.value,
                **family,
                **claims,
            },
        )
        digest = survivors.sha256 if record is None else record["family_sha256"]
        if registered:
            digest = signing.Signer.digest(
                {
                    "family": digest,
                    "registered": [
                        [i.identifier, i.sha256] for i in registered
                    ],
                }
            )
        return str(digest)

    def evaluate(
        self,
        runner: records.Docket | None,
        rows: tuple[pandas.DataFrame, pandas.Series],
    ) -> records.Output | None:
        """Runs the registered claims on the opened rows.

        Args:
            runner: Registered claims, or None.
            rows: The opened rows of `C`.

        Returns:
            What the runner produced; every claim `failed` when it crashed
            (the crash is written to the log as `claims_failed`); None
            without a runner.

        Raises:
            LeakageError: If the runner raises it: a gate refused (a reuse
                journal of other rows, `thresholdout.Thresholdout.resume`),
                so the refusal is logged as `claims_failed` and propagated.
        """
        if runner is None:
            return None
        try:
            return runner.run(*rows)
        except Exception as failure:
            # handled: claim runner crash logged to custody log; claims marked
            # FAILED; a gate's LeakageError is logged and propagated
            failed = records.Policy().phrase(
                "evaluating the registered claims", failure
            )
            self.log.append(
                "C", "claims_failed", records.ACTOR, {"reason": failed}
            )
            if isinstance(failure, errors.LeakageError):
                raise
            logger.warning("the registered claims crashed; they fail")
            return records.Output(
                statuses={
                    i.identifier: records.FAILED for i in runner.registered
                },
                documents={},
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Opening:
    """The single opening of `C` for one frozen survivor family.

    Attributes:
        ledger: The ledger with frozen survivors.
        terms: The rule, level, encoder, withdrawal accounting and claim
            runner.
        policy: Failure policy, named in a crash's reason.
    """

    ledger: scmle.assurance.ledger.ledger.Ledger
    terms: records.Terms
    policy: str = records.UNCONFIRMED

    @classmethod
    def confirm(
        cls,
        ledger: scmle.assurance.ledger.ledger.Ledger,
        source: records.Source | None,
        *,
        alpha: Fraction,
        rule: budget.Correction = budget.Correction.BY,
        policy: str = records.UNCONFIRMED,
        controlled: bool = True,
        log: records.Log | None = None,
        encode: Callable[[pandas.Series], Any] = evaluation.Verification.encode,
        withdrawal: records.Withdrawal | None = None,
        docket: records.Docket | None = None,
        register: usage.Register | None = None,
        reuse: thresholdout.Session | None = None,
    ) -> records.Confirmation:
        """Freezes the survivors and tests them once on the confirmation set.

        Args:
            ledger: The run's ledger, after exploration and the control.
            source: The sealed confirmation set, or None when no `C` exists.
            alpha: The confirmation level (the charter's).
            rule: `by` (default), `bh`, `holm` or `bonferroni`.
            policy: Failure policy, `unconfirmed` (default) or `thresholdout`
                (needs `reuse`); refused first by `Policy.match`.
            controlled: Whether a missing control blocks promotion.
            log: Log of the events (the sealed set's own if omitted).
            encode: Codes the opened target exactly as exploration did.
            withdrawal: Survivors an exploration-only rule removed.
            docket: Claims registered and evaluated on the opening.
            register: The record of this confirmation set across runs.
            reuse: Adaptive queries answered through Thresholdout.

        Returns:
            The confirmation, also recorded in the ledger. Cases that stop
            before testing and failures while opening or testing are
            returned with a matching outcome and unverified claims.

        Raises:
            LeakageError: If the confirmation was already performed (in this
                run or, by `register`, in another) or a frozen candidate has
                seen the rows of `C` (`Ledger.unseen`); the attempt is logged
                and recorded as a refusal. A `LeakageError` from opening the
                set and a `LedgerError` from registering, freezing or
                accounting propagate.
        """
        records.Policy(name=policy).match(reuse)
        if reuse is not None:
            docket = records.Docket.merge(docket, reuse.docket())
        if ledger.confirmation is not None:
            Custody(
                log=log or (source.log if source is not None else None)
            ).deny()
            reason = (
                "the confirmation set was already used for the confirmation"
            )
            ledger.refuse("C", reason)
            logger.debug("refused a second opening of C")
            raise errors.LeakageError(reason)
        family = evaluation.Family(ledger=ledger)
        record = family.enter(withdrawal, docket)
        blocked = family.screen(source, record, controlled)
        terms = records.Terms(
            rule=rule, alpha=alpha, encode=encode, record=record, runner=docket
        )
        opening = cls(ledger=ledger, terms=terms, policy=policy)
        if source is None or (blocked is not None and docket is None):
            return opening.halt(blocked)
        log = log or source.log
        spent = None if register is None else register.record()
        if spent is not None:
            Custody(log=log).deny()
            ledger.refuse("C", spent)
            logger.debug("refused a confirmation set another run spent")
            raise errors.LeakageError(spent)
        return opening.unseal(source, log, blocked)

    def finish(
        self,
        *,
        outcome: str,
        reason: str,
        claims: tuple[qualification.Claim, ...],
        checks: tuple[qualification.Check, ...],
        head: str | None,
        ran: records.Output | None = None,
    ) -> records.Confirmation:
        """Writes the confirmation row and builds the result.

        Args:
            outcome: Outcome code of the confirmation.
            reason: One sentence for the report.
            claims: One claim per survivor.
            checks: The checks on `C` (empty when `C` was not tested).
            head: Custody log head after the open, or None.
            ran: What the claim runner produced, or None if it was not
                evaluated (no `C`, or the opening failed).

        Returns:
            The confirmation, after its row has been sealed into the ledger
            (a `LedgerError` if the survivors have not been frozen).
        """
        survivors = evaluation.Family(ledger=self.ledger).survivors
        terms = self.terms
        body: dict[str, Any] = {
            "outcome": outcome,
            "reason": reason,
            "rule": terms.rule.value,
            "alpha_confirm": str(terms.alpha),
            "confirmed": [
                c.identifier
                for c in claims
                if c.tier is qualification.Tier.CONFIRMED
            ],
            "custody_head": head,
        }
        if terms.record is not None:
            body["stage_two"] = dict(terms.record)
        registered, documents = (
            (None, {})
            if terms.runner is None
            else terms.runner.account(body, ran)
        )
        self.ledger.seal(body)
        logger.info("the confirmation ended %s", outcome)
        return records.Confirmation(
            outcome=outcome,
            reason=reason,
            claims=claims,
            checks=checks,
            rule=terms.rule.value,
            confirm=terms.alpha,
            survivors_sha256=survivors.sha256,
            ledger_head=self.ledger.head,
            head=head,
            control=self.ledger.control,
            second=None if terms.record is None else dict(terms.record),
            registered=registered,
            documents=documents,
        )

    def halt(
        self,
        blocked: Blocked | None,
        log: Any = None,
        ran: records.Output | None = None,
    ) -> records.Confirmation:
        """Writes a confirmation that tested nothing on `C`.

        Args:
            blocked: The outcome code, sentence and unverified claims; None
                when no confirmation set exists.
            log: The custody log whose head is recorded, or None before `C`
                was reached.
            ran: What the claim runner produced, or None if it was not
                evaluated.

        Returns:
            The confirmation, after its row has been sealed into the ledger.
        """
        if blocked is None:
            blocked = (
                records.NO_CONFIRMATION_SET,
                "no confirmation set exists for this run",
                evaluation.Family(ledger=self.ledger).disclaim(
                    "no confirmation set"
                ),
            )
        outcome, reason, held = blocked
        return self.finish(
            outcome=outcome,
            reason=reason,
            claims=held,
            checks=(),
            head=Custody(log=log).tip(),
            ran=ran,
        )

    def unseal(
        self, source: records.Source, log: Any, blocked: Blocked | None
    ) -> records.Confirmation:
        """Opens `C` once, evaluates the registered claims, tests the family.

        The `selection_frozen` event is written and the claim set hashed
        (`Custody.preregister`) before the release is bound and opened.

        Args:
            source: The sealed confirmation set.
            log: The custody log.
            blocked: Why the family cannot be promoted, or None; `C` is then
                opened for the registered claims only.

        Returns:
            The confirmation. A failure while opening or testing gives a
            `pipeline_failure` outcome with unverified claims.

        Raises:
            LeakageError: If opening the set raises it, or a frozen candidate
                has seen the rows of `C` (`Ledger.unseen`): before the
                opening by the row ids, after it by the content, before any
                evidence is computed.
        """
        terms = self.terms
        registered = () if terms.runner is None else terms.runner.registered
        ids = sorted(int(i) for i in source.ids)
        self.ledger.unseen("C", (signing.Signer.digest({"ids": ids}),), log)
        claims = Custody(log=log).preregister(
            self.ledger,
            self.ledger.freeze(),
            terms.rule,
            terms.record,
            registered,
        )
        head = self.ledger.head
        try:
            if not source.committed:
                source.commit(claims, head)
            rows = source.open(
                source.mint(),
                actor=records.ACTOR,
                claims_hash=claims,
                ledger_hash=head,
            )
        except errors.LeakageError:
            raise
        except Exception as failure:  # noqa: BLE001 -- a failed opening is recorded as a pipeline-failure outcome, not raised
            # handled: opening failure returned as pipeline_failure outcome
            # with reason
            family = evaluation.Family(ledger=self.ledger)
            return self.halt(
                family.crash("opening C", failure, self.policy), log
            )
        self.ledger.unseen("C", (usage.Use.fingerprint(*rows),), log)
        logger.info("opened C once")
        ran = Custody(log=log).evaluate(terms.runner, rows)
        if blocked is not None:
            outcome, reason, held = blocked
            reason += "; C was opened for the registered claims only"
            return self.halt((outcome, reason, held), log, ran)
        return self.adjudicate(rows, log, ran)

    def adjudicate(
        self,
        rows: tuple[pandas.DataFrame, pandas.Series],
        log: Any,
        ran: records.Output | None,
    ) -> records.Confirmation:
        """Tests the family on the opened rows and writes the confirmation.

        Args:
            rows: The opened rows of `C`.
            log: The custody log.
            ran: What the claim runner produced, or None.

        Returns:
            The `confirmed` outcome, or `pipeline_failure` with unverified
            claims when testing fails.
        """
        terms = self.terms
        record = terms.record
        try:
            claims, checks = evaluation.Verification(ledger=self.ledger).verify(
                rows, terms.rule, terms.alpha, terms.encode, record
            )
        except Exception as failure:  # noqa: BLE001 -- a failed test on C is recorded as a pipeline-failure outcome, not raised
            # handled: testing failure returned as pipeline_failure outcome
            # with reason
            family = evaluation.Family(ledger=self.ledger)
            crashed = family.crash("testing on C", failure, self.policy)
            return self.halt(crashed, log, ran)
        done = sum(1 for c in claims if c.tier is qualification.Tier.CONFIRMED)
        tested = len(claims) - (
            0 if record is None else len(record["withdrawn"])
        )
        return self.finish(
            outcome=records.CONFIRMED,
            reason=(
                f"{done} of {tested} survivors confirmed on C by "
                f"{terms.rule.value} at {float(terms.alpha):g}"
            ),
            claims=claims,
            checks=checks,
            head=Custody(log=log).tip(),
            ran=ran,
        )
