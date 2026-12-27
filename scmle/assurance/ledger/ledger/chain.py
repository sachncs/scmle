"""The hash chain of a ledger and the replay of its rows."""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
from fractions import Fraction
import json
from pathlib import Path
from typing import Any
from typing import Protocol

from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import records
from scmle.contracts import qualification

# Relative tolerance between a stored e-value and the calibrated p-value it
# must equal. The writer computes it with the same calibrator and JSON keeps
# a float's exact value (shortest repr round-trips), so the two agree to the
# last bit unless the platforms' `pow` differ, by at most a few units in the
# last place (about 2e-16 each). 1e-12 is some 4,500 of those units, wide
# enough for any correctly rounded `pow`, and far below any change to an
# e-value that could move a decision.
TOLERANCE = 1e-12


class Keeper(Protocol):
    """Where the head of a chain is kept outside its file (`anchor.Anchor`)."""

    def write(self, chain: "Chain") -> None:
        """Records the chain's current head.

        Args:
            chain: The chain whose head is recorded.
        """
        ...


class Chain:
    """The rows of a ledger and the replay of the exploration rows."""

    def __init__(self, path: Path | None) -> None:
        """Creates an empty, unopened ledger; use `create`, `load`, `open`."""
        self.path = path
        self.rows: list[dict[str, Any]] = []
        self.hypotheses: dict[str, records.Hypothesis] = {}
        self.results: dict[str, records.Outcome] = {}
        self.header: dict[str, Any] = {}
        self.rule: online_fdr.Tester | None = None
        self.config: online_fdr.Settings | None = None
        self.state = online_fdr.State()
        self.remaining: records.Selection | None = None
        self.control: dict[str, Any] | None = None
        self.diagnostics: list[qualification.Check] = []
        self.confirmation: dict[str, Any] | None = None
        self.claims: dict[str, dict[str, Any]] = {}
        self.freezes: dict[str, str] = {}
        self.exposures: list[dict[str, Any]] = []
        self.refusals: list[dict[str, Any]] = []
        self.anchor: Keeper | None = None
        self.seed = 0
        # Tests the identity's earlier ledgers took (`anchor.Anchor.carry`);
        # this ledger's first hypothesis is test `offset + 1` of the rule.
        self.offset = 0

    @property
    def head(self) -> str:
        """Hash of the last row (the genesis hash for an empty ledger)."""
        return str(self.rows[-1]["hash"]) if self.rows else records.GENESIS

    @property
    def sealed(self) -> str | None:
        """Hash of the confirmation row, or None before the confirmation.

        Refusal rows may follow the confirmation, so the head moves after a
        refused second opening while this hash stays the one the claims
        file names.
        """
        for row in reversed(self.rows):
            if row["kind"] == records.CONFIRMATION:
                return str(row["hash"])
        return None

    @property
    def wealth(self) -> Fraction:
        """The wealth of the online rule at present."""
        return self.tester().wealth(self.state)

    @property
    def frozen(self) -> bool:
        """Whether the survivors were frozen (no more hypotheses)."""
        return self.remaining is not None

    def tester(self) -> online_fdr.Tester:
        """Returns the online rule, which exists once the `open` row is in.

        Returns:
            The online rule built from the `open` row.

        Raises:
            LedgerError: If there is no `open` row yet.
        """
        if self.rule is None:
            raise records.LedgerError("ledger has no open row")
        return self.rule

    def guard(self) -> None:
        """Requires that the survivors are not yet frozen.

        Hypotheses may only be added before the survivors are frozen.

        Raises:
            LedgerError: If the survivors are frozen.
        """
        if self.remaining is not None:
            raise records.LedgerError("survivors are frozen: no new hypotheses")

    def apply(self, body: Mapping[str, Any]) -> None:
        """Reads the header and builds the rule.

        A ledger that continues its data identity's budget
        (`anchor.Anchor.carry`) starts the rule at the state its ``open``
        row carries, so every replayed level and wealth follows on from the
        earlier ledgers of the identity.

        Args:
            body: The `open` row's content.

        Raises:
            LedgerError: If the ledger is not at the current version (an
                older ledger is refused, not migrated), the stored rule is
                invalid or the carried state does not parse.
        """
        version = body.get("ledger_version")
        if version != records.LEDGER_VERSION:
            raise records.LedgerError(
                f"ledger version {version!r} is not supported: this build "
                f"reads only version {records.LEDGER_VERSION}; re-run the "
                "exploration to write a current ledger"
            )
        try:
            self.config = online_fdr.Settings.decode(body["rule"])
        except (KeyError, ValueError) as error:
            raise records.LedgerError(
                f"invalid rule in the ledger: {error}"
            ) from error
        self.rule = self.config.build()
        self.state = self.rule.initial()
        carried = body.get("carried")
        if carried is not None:
            try:
                self.state = online_fdr.State.decode(carried["state"])
            except (KeyError, TypeError, ValueError) as error:
                raise records.LedgerError(
                    f"invalid carried state in the ledger: {error}"
                ) from error
            self.offset = self.state.tests
        self.header = dict(body)
        self.seed = int(body["seed"])

    def enrol(self, body: Mapping[str, Any]) -> None:
        """Adds a hypothesis to the registry.

        Args:
            body: The `register` row's content.

        Raises:
            LedgerError: If the survivors are frozen, the registration is
                invalid, its id is not the next sequential one, its name
                is already registered or its freeze hash is missing or is
                not the hash of its candidate and test (`Test.freeze`).
        """
        self.guard()
        try:
            spec = records.Test.decode(body["spec"])
            hypothesis_id = str(body["hypothesis_id"])
            frozen = str(body["frozen"])
        except (KeyError, ValueError) as error:
            raise records.LedgerError(
                f"invalid registration: {error}"
            ) from error
        if hypothesis_id != f"h{len(self.hypotheses) + 1:06d}":
            raise records.LedgerError("hypothesis ids must be sequential")
        if any(h.spec.name == spec.name for h in self.hypotheses.values()):
            raise records.LedgerError(
                f"hypothesis name {spec.name!r} is registered"
            )
        if frozen != spec.freeze():
            raise records.LedgerError(
                f"registration {hypothesis_id} does not freeze its own "
                "candidate and test"
            )
        self.hypotheses[hypothesis_id] = records.Hypothesis(hypothesis_id, spec)
        self.freezes[hypothesis_id] = frozen


class Tally(Chain):
    """Replays the result rows of a ledger through its online rule."""

    def replay(self, body: Mapping[str, Any]) -> None:
        """Replays one result through the rule and stores it.

        Args:
            body: The `result` row's content.

        Raises:
            LedgerError: If the survivors are frozen, the hypothesis is
                unregistered or already tested, the result does not name the
                freeze hash of its registration (its evidence was opened
                before, or apart from, its freeze), the evidence is invalid,
                the replayed level, decision, late rejections or wealth
                differs from the stored one, the e-value is not the
                calibrated p-value, or the decision is invalid.
        """
        self.guard()
        rule = self.tester()
        hypothesis_id = self.admit(body)
        evidence = body["evidence"]
        try:
            step = rule.step(
                self.state,
                online_fdr.Evidence(p=evidence["p"], e=evidence["e"]),
            )
        except ValueError as error:
            raise records.LedgerError(f"invalid evidence: {error}") from error
        late = self.late(step)
        stored = (
            body["level"],
            body["rejected"],
            body["wealth_before"],
            body["wealth_after"],
            list(body["added"]),
        )
        replayed = (
            str(step.level),
            step.rejected,
            str(step.wealth_before),
            str(step.wealth_after),
            list(late),
        )
        if stored != replayed:
            raise records.LedgerError(
                f"replay of {hypothesis_id} differs from the stored "
                f"decision: stored {stored}, replayed {replayed}"
            )
        self.audit(rule, evidence)
        check = (
            None
            if body["check"] is None
            else qualification.Check.decode(body["check"])
        )
        decision = body["decision"]
        if decision not in records.Outcome.choices(
            step.exhausted, step.rejected, check is not None
        ):
            raise records.LedgerError(f"invalid decision for {hypothesis_id}")
        self.results[hypothesis_id] = records.Outcome(
            hypothesis=hypothesis_id,
            check=check,
            e_value=body["e_value"],
            level=step.level,
            decision=decision,
            wealth_before=step.wealth_before,
            wealth_after=step.wealth_after,
            reason=body.get("reason", ""),
        )
        for earlier in late:
            self.results[earlier] = dataclasses.replace(
                self.results[earlier],
                decision=records.REJECT,
                reason=f"rejected late by online e-BH at {hypothesis_id}",
            )
        self.state = step.state

    def admit(self, body: Mapping[str, Any]) -> str:
        """Requires a result for a registered, untested, frozen hypothesis.

        Args:
            body: The `result` row's content.

        Returns:
            The id of the hypothesis the result belongs to.

        Raises:
            LedgerError: If the hypothesis is unregistered or already
                tested, or the result does not name the freeze hash of its
                registration.
        """
        hypothesis_id = body.get("hypothesis_id")
        if hypothesis_id not in self.hypotheses:
            raise records.LedgerError(
                f"result for unregistered hypothesis {hypothesis_id!r}: "
                "registration must precede evaluation"
            )
        if hypothesis_id in self.results:
            raise records.LedgerError(
                f"hypothesis {hypothesis_id} was already tested"
            )
        if body.get("frozen") != self.freezes[hypothesis_id]:
            raise records.LedgerError(
                f"the evidence of {hypothesis_id} was opened before its "
                "freeze: the result does not name the hash its registration "
                "froze"
            )
        return str(hypothesis_id)

    def late(self, step: online_fdr.Step) -> tuple[str, ...]:
        """Names the earlier hypotheses a step rejects late.

        Only online e-BH fills `Step.added`; its entries are the 1-based
        test times of earlier hypotheses, and the results are kept in test
        order, so time ``t`` is the ``(t - offset)``-th tested hypothesis of
        this ledger. A time within the earlier ledgers of the identity
        (``t <= offset``) names a hypothesis whose confirmation is already
        settled there, so it is not named here.

        Args:
            step: The rule's step for the hypothesis being tested.

        Returns:
            The ids of the hypotheses of this ledger rejected late, in test
            order.
        """
        order = list(self.results)
        return tuple(
            order[time - 1 - self.offset]
            for time in step.added
            if time > self.offset
        )

    def audit(
        self, rule: online_fdr.Tester, evidence: Mapping[str, Any]
    ) -> None:
        """Checks that a stored e-value is the calibrated p-value.

        Every e-value rule (`online_fdr.Calibrated`: e-LOND, online e-BH and
        alpha-spending) given both a p-value and an e-value is checked.

        Args:
            rule: The online rule.
            evidence: The stored evidence with its ``p`` and ``e`` entries.

        Raises:
            LedgerError: If the e-value differs from the calibrated p-value
                by more than ``TOLERANCE * max(1, calibrated value)``.
        """
        if (
            isinstance(rule, online_fdr.Calibrated)
            and evidence["p"] is not None
            and evidence["e"] is not None
        ):
            expected = online_fdr.calibrate(evidence["p"], rule.kappa)
            if abs(evidence["e"] - expected) > TOLERANCE * max(1.0, expected):
                raise records.LedgerError(
                    "stored e-value is not the calibrated p"
                )


class Replay(Tally):
    """Chains rows and replays the control, claim and closing rows."""

    def benchmark(self, body: Mapping[str, Any]) -> None:
        """Stores the negative-control summary (before the survivors).

        A control row after the survivors are frozen is refused with a
        `LedgerError`.

        Args:
            body: The `control` row's content.
        """
        self.guard()
        self.control = dict(body)

    def diagnose(self, body: Mapping[str, Any]) -> None:
        """Stores a detector check; it never touches the online rule.

        Args:
            body: The `diagnostic` row's content.

        Raises:
            LedgerError: If the survivors are frozen or the check read a set
                other than the exploration set.
        """
        self.guard()
        check = qualification.Check.decode(body["check"])
        if check.subset is not qualification.Subset.EXPLORATION:
            raise records.LedgerError(
                "diagnostics may only read the exploration set"
            )
        self.diagnostics.append(check)

    def lodge(self, body: Mapping[str, Any]) -> None:
        """Registers a claim by the hash of its registration.

        Args:
            body: The `claim` row's content.

        Raises:
            LedgerError: If the survivors are frozen or the claim id is
                already used by a claim or a hypothesis.
        """
        self.guard()
        claim_id = qualification.Field("claim_id").require(
            str(body["claim_id"])
        )
        if claim_id in self.claims or claim_id in self.hypotheses:
            raise records.LedgerError(
                f"claim {claim_id!r} is already registered"
            )
        self.claims[claim_id] = {
            "claim_id": claim_id,
            "kind": qualification.Field("kind").require(str(body["kind"])),
            "statement": qualification.Field("statement").require(
                str(body["statement"])
            ),
            "sha256": qualification.Field("sha256").require(
                str(body["sha256"])
            ),
        }

    def survive(self, body: Mapping[str, Any]) -> None:
        """Freezes the survivor set, which must be the rejected hypotheses.

        Args:
            body: The `survivors` row's content.

        Raises:
            LedgerError: If the survivors are already frozen, the ids differ
                from the rejected hypotheses or the hash does not match.
        """
        self.guard()
        ids = tuple(
            i
            for i in self.hypotheses
            if i in self.results and self.results[i].rejected
        )
        specs = {i: h.spec for i, h in self.hypotheses.items()}
        if tuple(body["ids"]) != ids:
            raise records.LedgerError(
                "survivors differ from the rejected hypotheses"
            )
        if body["sha256"] != records.fingerprint(ids, specs):
            raise records.LedgerError("survivor hash does not match")
        self.remaining = records.Selection(ids, str(body["sha256"]))

    def conclude(self, body: Mapping[str, Any]) -> None:
        """Seals the ledger with the confirmation outcome.

        Args:
            body: The `confirmation` row's content.

        Raises:
            LedgerError: If the survivors are not frozen, the row names
                different survivors, or (when claims are registered) its
                ``claims`` mapping does not name exactly the registered
                claims, each with the hash it was frozen with.
        """
        if self.remaining is None:
            raise records.LedgerError("confirmation needs frozen survivors")
        if body.get("survivors_sha256") != self.remaining.sha256:
            raise records.LedgerError("confirmation names different survivors")
        if self.claims:
            recorded = body.get("claims")
            if not isinstance(recorded, Mapping) or set(recorded) != set(
                self.claims
            ):
                raise records.LedgerError(
                    "the confirmation must state the outcome of every "
                    "registered claim"
                )
            for claim_id, known in self.claims.items():
                entry = recorded[claim_id]
                if (
                    not isinstance(entry, Mapping)
                    or entry.get("sha256") != known["sha256"]
                ):
                    raise records.LedgerError(
                        f"the evidence of claim {claim_id!r} was opened "
                        "against a registration other than its freeze"
                    )
        self.confirmation = dict(body)

    def observe(self, body: Mapping[str, Any]) -> None:
        """Stores which data a set of candidates has seen.

        Args:
            body: The `exposure` row's content: the split label, the data
                fingerprints and the candidates (`records.EVERY` for every
                candidate of the run).

        Raises:
            LedgerError: If the split is blank, no fingerprint is given or a
                named candidate is neither a hypothesis nor a claim.
        """
        split = qualification.Field("split").require(str(body["split"]))
        prints = [str(p) for p in body["fingerprints"]]
        if not prints:
            raise records.LedgerError("an exposure names at least one print")
        candidates = body["candidates"]
        if candidates != records.EVERY:
            unknown = [
                c
                for c in candidates
                if c not in self.hypotheses and c not in self.claims
            ]
            if unknown:
                raise records.LedgerError(
                    f"exposure names unknown candidates {unknown}"
                )
            candidates = [str(c) for c in candidates]
        self.exposures.append(
            {"split": split, "fingerprints": prints, "candidates": candidates}
        )

    def decline(self, body: Mapping[str, Any]) -> None:
        """Stores a refused opening; it may follow the confirmation.

        Args:
            body: The `refusal` row's content: the split and the reason.
        """
        self.refusals.append(
            {
                "split": qualification.Field("split").require(
                    str(body["split"])
                ),
                "reason": qualification.Field("reason").require(
                    str(body["reason"])
                ),
            }
        )

    def commit(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        """Chains a new row, ingests it and persists it.

        Args:
            kind: Row kind (`open`, `register`, `result`, ...).
            body: The row's JSON-ready content.

        Returns:
            The stored row, with its sequence number, previous hash and own
            hash. The new head is then recorded by the anchor, if any, after
            the row is on disk (so an interrupted write leaves the file one
            row ahead of its anchor, never behind).

        Raises:
            LedgerError: If `ingest` refuses the row; nothing is then written
                to the file.
        """
        content = {
            "seq": len(self.rows),
            "kind": kind,
            "body": body,
            "prev": self.head,
        }
        row = {**content, "hash": records.digest(content)}
        self.ingest(row)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        if self.anchor is not None:
            self.anchor.write(self)
        return row

    def ingest(self, row: Mapping[str, Any]) -> None:
        """Checks one row against the chain and the rules, then applies it.

        Args:
            row: The row.

        Raises:
            LedgerError: On a broken link, wrong order or replay mismatch, an
                unknown row kind, a row other than a refusal after the
                confirmation, or a row whose body is malformed.
        """
        if set(row) != {"seq", "kind", "body", "prev", "hash"}:
            raise records.LedgerError(
                f"ledger row {len(self.rows)} has wrong fields"
            )
        content = {k: row[k] for k in ("seq", "kind", "body", "prev")}
        if (
            row["seq"] != len(self.rows)
            or row["prev"] != self.head
            or row["hash"] != records.digest(content)
        ):
            raise records.LedgerError(
                f"ledger chain broken at row {len(self.rows)}"
            )
        kind, body = row["kind"], row["body"]
        if not self.rows and kind != records.OPEN:
            raise records.LedgerError("the first ledger row must be 'open'")
        if self.rows and kind == records.OPEN:
            raise records.LedgerError("a ledger has exactly one 'open' row")
        if self.confirmation is not None and kind != records.REFUSAL:
            raise records.LedgerError("no row may follow the confirmation")
        handlers: dict[str, Callable[[Mapping[str, Any]], None]] = {
            records.OPEN: self.apply,
            records.REGISTER: self.enrol,
            records.RESULT: self.replay,
            records.CONTROL: self.benchmark,
            records.DIAGNOSTIC: self.diagnose,
            records.CLAIM: self.lodge,
            records.SURVIVORS: self.survive,
            records.CONFIRMATION: self.conclude,
            records.EXPOSURE: self.observe,
            records.REFUSAL: self.decline,
        }
        if kind not in handlers:
            raise records.LedgerError(f"unknown ledger row kind {kind!r}")
        try:
            handlers[kind](body)
        except records.LedgerError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise records.LedgerError(
                f"malformed {kind} row {len(self.rows)}: {error!r}"
            ) from error
        self.rows.append(dict(row))
