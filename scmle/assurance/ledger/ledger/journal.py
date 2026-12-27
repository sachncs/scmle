"""Registration and testing of hypotheses, and the ledger itself."""

from collections.abc import Mapping
from fractions import Fraction
import json
import logging
from pathlib import Path
from typing import Any
from typing import TYPE_CHECKING

import pandas

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import chain
from scmle.assurance.ledger.ledger import records
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing
from scmle.runtime import randomness

if TYPE_CHECKING:
    import scmle.assurance.ledger.ledger.anchor

logger = logging.getLogger(__name__)


class Journal(chain.Replay):
    """Registers hypotheses and claims and records their results."""

    def register(self, spec: records.Test) -> records.Hypothesis:
        """Registers a hypothesis before any data is touched.

        The register row stores the freeze hash of the candidate and its
        test (`Test.freeze`); its result must name that hash.

        Args:
            spec: The specification of the hypothesis.

        Returns:
            The registered hypothesis, with its assigned id.

        Raises:
            LedgerError: If the survivors are frozen, the name repeats or the
                hypothesis reads a set other than `X`.
        """
        if spec.subset is not qualification.Subset.EXPLORATION:
            raise records.LedgerError(
                "only exploration-set hypotheses are registered"
            )
        hypothesis_id = f"h{len(self.hypotheses) + 1:06d}"
        self.commit(
            records.REGISTER,
            {
                "hypothesis_id": hypothesis_id,
                "spec": spec.encode(),
                "frozen": spec.freeze(),
            },
        )
        return self.hypotheses[hypothesis_id]

    def enroll(
        self, claim_id: str, kind: str, statement: str, sha256: str
    ) -> dict[str, Any]:
        """Registers a claim by hash before the survivors are frozen.

        The claim is evaluated once, on `C`, inside the single opening, and
        the confirmation row must record its outcome. Registering the same
        claim again with the same hash returns the stored record. The ledger
        refuses the registration with a `LedgerError` if the survivors are
        frozen, or the id is registered with another hash or is a hypothesis
        id.

        Args:
            claim_id: Unique id of the claim.
            kind: What the claim is.
            statement: The claim in words.
            sha256: Hash of the claim's registration.

        Returns:
            The stored record of the claim.
        """
        known = self.claims.get(claim_id)
        if known is not None and known["sha256"] == sha256:
            return known
        self.commit(
            records.CLAIM,
            {
                "claim_id": claim_id,
                "kind": kind,
                "statement": statement,
                "sha256": sha256,
            },
        )
        return self.claims[claim_id]

    def pending(self, hypothesis: records.Hypothesis) -> None:
        """Requires an untested hypothesis of this ledger.

        Args:
            hypothesis: The hypothesis to check.

        Raises:
            LedgerError: If it is not registered in this ledger or has
                already been tested.
        """
        known = self.hypotheses.get(hypothesis.identifier)
        if known is None or known != hypothesis:
            raise records.LedgerError(
                f"hypothesis {hypothesis.identifier} is not registered: "
                "registration must precede evaluation"
            )
        if hypothesis.identifier in self.results:
            raise records.LedgerError(
                f"hypothesis {hypothesis.identifier} was already tested"
            )

    def test(
        self,
        hypothesis: records.Hypothesis,
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> records.Outcome:
        """Runs a hypothesis' statistic on exploration data and records it.

        If the rule has no level left (the budget is exhausted), the
        statistic is not computed and the hypothesis is recorded as
        `exhausted`, an explicit, logged refusal.

        Args:
            hypothesis: A registered hypothesis.
            features: Exploration features (never confirmation data). The
                column named by the specification is read, or the first
                column if it names none.
            target: Exploration target, or class codes.

        Returns:
            The recorded result. A hypothesis that is unregistered or already
            tested is refused with a `LedgerError`.
        """
        self.pending(hypothesis)
        rule = self.tester()
        if rule.level(self.state) == 0:
            return self.abstain(
                hypothesis, "budget exhausted: descriptive only"
            )
        spec = hypothesis.spec
        column = features[spec.column] if spec.column else features.iloc[:, 0]
        outcome = bivariate.Statistic.named(spec.statistic).calculate(
            column.to_numpy(dtype=float),
            target.to_numpy(dtype=float),
            spec.direction,
        )
        return self.record(hypothesis, outcome)

    def record(
        self, hypothesis: records.Hypothesis, outcome: bivariate.Outcome
    ) -> records.Outcome:
        """Records an outcome computed elsewhere for a registered hypothesis.

        Args:
            hypothesis: A registered, untested hypothesis.
            outcome: The p-value and statistics of its test on `X`.

        Returns:
            The recorded result: `exhausted` when the rule had no level left
            for it, otherwise `reject` or `retain`.
        """
        self.pending(hypothesis)
        rule = self.tester()
        step = rule.step(self.state, online_fdr.Evidence(p=outcome.p))
        index = len(self.results)
        if step.exhausted:
            decision = records.EXHAUSTED
        else:
            decision = records.REJECT if step.rejected else records.RETAIN
        check = qualification.Check(
            identifier=f"{hypothesis.identifier}:X",
            null=hypothesis.spec.null,
            statistic=outcome.statistic,
            p_value=outcome.p,
            interval=None,
            effect=outcome.effect,
            n=outcome.n,
            decision=(
                qualification.Decision.WARN
                if step.rejected
                else qualification.Decision.PASS
            ),
            subset=qualification.Subset.EXPLORATION,
            seeds=randomness.Stream(
                seed=self.seed,
                component=f"ledger.{hypothesis.spec.statistic}",
                index=index,
            ).path(),
            tier=qualification.Tier.UNVERIFIED,
        )
        return self.settle(
            hypothesis, check, outcome.p, step, decision, outcome.note
        )

    def abstain(
        self, hypothesis: records.Hypothesis, reason: str
    ) -> records.Outcome:
        """Logs a hypothesis that is not tested.

        It still uses its place in the sequence, as an untestable hypothesis
        that is never rejected.

        Args:
            hypothesis: A registered, untested hypothesis.
            reason: Why it was not tested.

        Returns:
            The recorded result, with decision `exhausted` when the rule had
            no level left for it (the "budget exhausted" refusal) and
            `not_tested` otherwise.
        """
        self.pending(hypothesis)
        rule = self.tester()
        step = rule.step(self.state, online_fdr.Evidence(p=1.0))
        decision = records.EXHAUSTED if step.exhausted else records.NOT_TESTED
        return self.settle(hypothesis, None, 1.0, step, decision, reason)

    def settle(
        self,
        hypothesis: records.Hypothesis,
        check: qualification.Check | None,
        p: float,
        step: online_fdr.Step,
        decision: str,
        reason: str,
    ) -> records.Outcome:
        """Writes the result row for a computed step.

        The row also names the earlier hypotheses the step rejects late
        (online e-BH, `Step.added`); replay marks them rejected, so they
        join the survivors.

        Args:
            hypothesis: The hypothesis the step belongs to.
            check: The check on `X`, or None if it was not tested.
            p: The p-value given to the rule.
            step: The rule's step for this hypothesis.
            decision: `reject`, `retain`, `exhausted` or `not_tested`.
            reason: Why it was not tested or refused, or an empty string.

        Returns:
            The result as stored in the ledger.
        """
        late = self.late(step)
        if late:
            logger.info(
                "online e-BH rejects %s late, at %s",
                ", ".join(late),
                hypothesis.identifier,
            )
        self.commit(
            records.RESULT,
            {
                "hypothesis_id": hypothesis.identifier,
                "frozen": self.freezes[hypothesis.identifier],
                "check": None if check is None else check.encode(),
                "evidence": {"p": p, "e": step.e_value},
                "e_value": step.e_value,
                "level": str(step.level),
                "rejected": step.rejected,
                "decision": decision,
                "wealth_before": str(step.wealth_before),
                "wealth_after": str(step.wealth_after),
                "added": list(late),
                "reason": reason,
            },
        )
        return self.results[hypothesis.identifier]

    def decision(self, hypothesis: records.Hypothesis) -> records.Outcome:
        """Looks up the recorded result of a hypothesis.

        Args:
            hypothesis: The hypothesis.

        Returns:
            Its recorded result.

        Raises:
            LedgerError: If it has not been tested.
        """
        result = self.results.get(hypothesis.identifier)
        if result is None:
            raise records.LedgerError(
                f"{hypothesis.identifier} has no result yet"
            )
        return result

    def survivors(self) -> tuple[records.Hypothesis, ...]:
        """Lists the rejected hypotheses so far.

        Returns:
            The rejected hypotheses, in registration order, including those
            online e-BH rejected after they were tested.
        """
        return tuple(
            h
            for i, h in self.hypotheses.items()
            if i in self.results and self.results[i].rejected
        )


class Exposure(Journal):
    """Records the controls, checks, exposures and refusals of a ledger."""

    def negatives(self, summary: Mapping[str, Any]) -> None:
        """Logs the negative-control summary; call before `freeze`.

        Args:
            summary: The JSON-ready summary; its hash is stored with it.
        """
        self.commit(
            records.CONTROL,
            {**summary, "sha256": signing.Signer.digest(dict(summary))},
        )

    def expose(
        self,
        split: str,
        fingerprints: tuple[str, ...],
        candidates: tuple[str, ...] | None = None,
    ) -> None:
        """Records that candidates have seen a split of the data.

        Recording the same exposure again writes nothing, so a resumed run
        does not repeat it.

        Args:
            split: Label of the split (``X`` for exploration).
            fingerprints: Fingerprints identifying the rows (a content
                fingerprint, a digest of the row ids).
            candidates: Hypothesis or claim ids that saw the rows, or None
                for every candidate of the run, present and future (all of
                them are chosen with the exploration set in view).
        """
        body = {
            "split": split,
            "fingerprints": list(fingerprints),
            "candidates": (
                records.EVERY if candidates is None else list(candidates)
            ),
        }
        if body in self.exposures:
            return
        self.commit(records.EXPOSURE, body)

    def seen(self, split: str, fingerprints: tuple[str, ...]) -> list[str]:
        """Lists the frozen candidates that have seen the given data.

        The frozen candidates are the survivors and the registered claims;
        a candidate has seen the data when an exposure names it (or every
        candidate) and carries the split label or one of the fingerprints.

        Args:
            split: Label of the split about to give evidence.
            fingerprints: Fingerprints of its rows.

        Returns:
            The ids of the candidates that saw the data (``*`` for every
            candidate), in ledger order and without repeats.
        """
        wanted = set(fingerprints)
        frozen = set(self.remaining.hypotheses if self.remaining else ())
        frozen |= set(self.claims)
        found: dict[str, None] = {}
        for exposure in self.exposures:
            if exposure["split"] != split and not wanted & set(
                exposure["fingerprints"]
            ):
                continue
            named = exposure["candidates"]
            if named == records.EVERY:
                found[records.EVERY] = None
            else:
                found.update(dict.fromkeys(c for c in named if c in frozen))
        return list(found)

    def unseen(
        self, split: str, fingerprints: tuple[str, ...], log: Any = None
    ) -> None:
        """Requires that no frozen candidate has seen the evidence data.

        Promotion evidence may come only from data the frozen candidates
        have not seen (an e-value or p-value computed on seen data is not
        valid under its null). A refusal is logged, written to `log` and
        recorded in the ledger (`refuse`).

        Args:
            split: Label of the split about to give evidence.
            fingerprints: Fingerprints of its rows.
            log: The custody log that receives a ``denied`` event, or None.

        Raises:
            LeakageError: If a frozen candidate has seen the data.
        """
        exposed = self.seen(split, fingerprints)
        if not exposed:
            return
        reason = (
            f"promotion evidence from {split} refused: the frozen "
            f"candidates {exposed} have already seen these rows"
        )
        self.refuse(split, reason, log)
        raise errors.LeakageError(reason)

    def refuse(self, split: str, reason: str, log: Any = None) -> None:
        """Logs and records a refused opening of a split.

        The refusal row may follow the confirmation, so a second opening of
        the confirmation set is recorded in the same chain.

        Args:
            split: Label of the split whose opening was refused.
            reason: Why it was refused.
            log: The custody log that receives a ``denied`` event (actor
                ``ledger``), or None.
        """
        logger.warning("refused opening %s: %s", split, reason)
        if log is not None:
            log.append(split, "denied", "ledger", {"reason": reason})
        self.commit(records.REFUSAL, {"split": split, "reason": reason})

    def inspect(self, check: qualification.Check, source: str) -> None:
        """Logs a detector check run on `X`; call before `freeze`.

        Args:
            check: The check; it must have read the exploration set.
            source: Which detector produced it, for the reader.
        """
        self.commit(
            records.DIAGNOSTIC, {"source": source, "check": check.encode()}
        )


class Ledger(Exposure):
    """The hypothesis ledger of one run (file-backed or in memory)."""

    @classmethod
    def create(
        cls,
        path: str | Path | None,
        *,
        charter_hash: str,
        config: online_fdr.Settings,
        alpha: Fraction,
        seed: int,
        carried: Mapping[str, Any] | None = None,
    ) -> "Ledger":
        """Starts a new ledger and writes its `open` row.

        Args:
            path: File to persist to, or None for an in-memory ledger.
            charter_hash: Hash of the governing charter.
            config: The online rule and its parameters.
            alpha: Level of the later confirmation.
            seed: The run seed.
            carried: The anchored head and rule state this ledger continues
                (`anchor.Anchor.carry`), written in the `open` row, or None
                to start with the full budget.

        Returns:
            The new ledger, holding only its `open` row.

        Raises:
            LedgerError: If the file already exists.
        """
        target = Path(path) if path is not None else None
        if target is not None and target.exists():
            raise records.LedgerError(
                f"{target} already exists; use Ledger.load"
            )
        ledger = cls(target)
        rule = config.build()
        extra = {} if carried is None else {"carried": dict(carried)}
        ledger.commit(
            records.OPEN,
            {
                **extra,
                "ledger_version": records.LEDGER_VERSION,
                "charter_hash": charter_hash,
                "rule": config.encode(),
                "guarantee": {
                    "statement": rule.guarantee.statement,
                    "assumptions": list(rule.guarantee.assumptions),
                    "citation": rule.guarantee.citation,
                    "verified": rule.guarantee.verified,
                    "dependence": rule.guarantee.dependence,
                },
                "alpha_confirm": str(alpha),
                "seed": seed,
            },
        )
        return ledger

    @classmethod
    def load(
        cls, path: str | Path, expected_head: str | None = None
    ) -> "Ledger":
        """Reads a ledger file, verifying the chain and replaying the rule.

        Args:
            path: The ledger file.
            expected_head: Head hash recorded elsewhere. When given, the last
                row must carry exactly this hash, which detects deleted rows
                at the end of the file.

        Returns:
            The ledger rebuilt from the file.

        Raises:
            LedgerError: If the file is missing or empty, a line is not JSON,
                a row fails its hash or `ingest` refuses it (broken chain,
                invalid order or content, a replayed level, decision or
                wealth that differs), or `expected_head` does not match.
        """
        source = Path(path)
        if not source.exists():
            raise records.LedgerError(f"ledger {source} does not exist")
        lines = [
            line
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ledger = cls(source)
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise records.LedgerError(
                    f"ledger row {index} is not JSON"
                ) from error
            ledger.ingest(row)
        if not ledger.rows:
            raise records.LedgerError("ledger is empty")
        if expected_head is not None and ledger.head != expected_head:
            raise records.LedgerError(
                "ledger head does not match the recorded head: rows were "
                "removed from the end or the file was replaced"
            )
        return ledger

    @classmethod
    def resume(
        cls, path: Path, charter: str, config: online_fdr.Settings
    ) -> "Ledger":
        """Loads a run's existing ledger, which must match its charter.

        Args:
            path: The ledger file.
            charter: Hash of the charter governing the run.
            config: The online rule the run asks for.

        Returns:
            The ledger loaded from the file.

        Raises:
            LedgerError: If the ledger belongs to another charter, was
                created with a different rule configuration or fails to
                load (see `load`).
        """
        ledger = cls.load(path)
        if ledger.header["charter_hash"] != charter:
            logger.error(
                "refusing the ledger %s: it belongs to charter %s, not %s",
                path,
                ledger.header["charter_hash"],
                charter,
            )
            raise records.LedgerError("ledger belongs to a different charter")
        if ledger.config != config:
            raise records.LedgerError(
                "ledger was created with a different rule"
            )
        return ledger

    @classmethod
    def open(
        cls,
        run_dir: str | Path,
        charter: Any,
        rule: str = online_fdr.ELOND,
        horizon: int | None = None,
        anchor: "scmle.assurance.ledger.ledger.anchor.Anchor | None" = None,
    ) -> "Ledger":
        """Opens the run's ledger, creating it on first use.

        With an `anchor` (the head kept in the ledger home, see `anchor`),
        the budget belongs to the data identity (`Anchor.identify`): a run
        directory without a ledger, or with a new seed or charter, on data
        whose identity already spent wealth continues from the anchored head
        with the wealth left (`Anchor.carry`), and the chain of the current
        ledger must pass through the anchored head, so a truncated or deleted
        ledger is refused and logged instead of starting again with the full
        exploration wealth. Every later row re-anchors the head.

        Args:
            run_dir: Run directory; the file is `hypothesis_ledger.jsonl`.
            charter: The `Charter` governing the run. Its
                exploration wealth is the FDR level of the online rule and its
                confirmation level is recorded in the `open` row of a new
                ledger.
            rule: `e-lond` (default), `e-bh` or `alpha-spending` (arbitrary
                dependence), `lord++` or `saffron` (independence only).
            horizon: The declared decision horizon ``H`` from which
                ``gamma_j = 1 / H`` is derived (`online_fdr.Discount`), or
                None for ``1 / (j (j + 1))``.
            anchor: Where the head is kept outside the run directory, or
                None to rely on the file alone.

        Returns:
            The existing ledger loaded from the run directory, or a new one
            if the file does not exist.

        Raises:
            LedgerError: If an existing ledger belongs to another charter or
                was created with a different rule configuration (rule, level,
                horizon or other parameters), fails to load (see `load`),
                does not pass through or continue the anchored head
                (`Anchor.verify`), or the anchored budget cannot be continued
                (`Anchor.carry`).
                An unknown `rule` or invalid `horizon` is refused with a
                `ValueError` by `online_fdr.Settings`.
        """
        directory = Path(run_dir)
        path = directory / records.FILE_NAME
        config = online_fdr.Settings(
            rule=rule,
            alpha=charter.budget.exploration.initial,
            horizon=horizon,
        )
        if path.exists():
            ledger = cls.resume(path, charter.digest, config)
        else:
            carried = None if anchor is None else anchor.carry(config)
            directory.mkdir(parents=True, exist_ok=True)
            ledger = cls.create(
                path,
                charter_hash=charter.digest,
                config=config,
                alpha=charter.budget.confirmation.alpha,
                seed=charter.seed,
                carried=carried,
            )
        if anchor is not None:
            anchor.verify(ledger)
            ledger.anchor = anchor
        return ledger

    def freeze(self) -> records.Selection:
        """Freezes the survivor set before the confirmation set is opened.

        Calling it again returns the same set.

        Returns:
            The frozen survivor set: the rejected hypotheses, in registration
            order, with their hash.

        Raises:
            LedgerError: If the freeze row was written but the set was not
                recorded (a defect, not a data error).
        """
        frozen = self.remaining
        if frozen is not None:
            return frozen
        kept = self.survivors()
        ids = tuple(h.identifier for h in kept)
        specs = {h.identifier: h.spec for h in kept}
        selection = records.Selection.create(ids, specs)
        self.commit(
            records.SURVIVORS,
            {"ids": list(ids), "sha256": selection.sha256},
        )
        if self.remaining is None:  # pragma: no cover - ingest sets it
            raise records.LedgerError("survivors were not frozen")
        return self.remaining

    def seal(self, body: Mapping[str, Any]) -> None:
        """Appends the confirmation row; nothing may follow it.

        Args:
            body: The confirmation content; the survivors' hash is added.

        Raises:
            LedgerError: If the survivors have not been frozen or `ingest`
                refuses the row (for example, registered claims without an
                outcome in ``body["claims"]``).
        """
        if self.remaining is None:
            raise records.LedgerError("freeze the survivors before confirming")
        self.commit(
            records.CONFIRMATION,
            {**body, "survivors_sha256": self.remaining.sha256},
        )

    def verify(self) -> None:
        """Checks the ledger against its file, or replays it if in memory.

        A file-backed ledger is reloaded from its path and compared with the
        rows in memory. An in-memory ledger replays its rows into a fresh
        ledger.

        Raises:
            LedgerError: If the reloaded file fails to load or differs from
                this ledger, or a replayed row is refused.
        """
        if self.path is None:
            reloaded = Ledger(None)
            for row in self.rows:
                reloaded.ingest(row)
            return
        again = Ledger.load(self.path)
        if again.rows != self.rows:
            raise records.LedgerError("ledger file differs from memory")
