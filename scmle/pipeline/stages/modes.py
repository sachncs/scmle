"""The ledger modes: how much of a project shares one error budget.

The product setting `Config.mode` picks one of four modes. Each builds its
own decision streams from `online_fdr` (`Mode.book`), and the claim ledger
of a charter run reads from it the exploration rule (`Mode.rule`) and
whether the ledger head is anchored in the ledger home (`Mode.registry`):

* `off`: no correction and no e-values. Every decision, and every
  exploration hypothesis, is a plain p-value test at its level
  (`online_fdr.Unadjusted`): a true null is rejected with probability at
  most alpha, by the definition of a valid p-value, and nothing bounds the
  errors across decisions. The ledger is not anchored.
* `decisions`: a valid e-value per decision and per exploration
  hypothesis, each rejected alone when ``e >= 1 / alpha``
  (`online_fdr.Separate`): Markov's inequality bounds each false rejection
  by alpha, and no level is shared between decisions or runs.
* `promotion`: only promotion decisions share a budget, an alpha-spending
  stream over the declared promotions (``P(any false promotion) <=
  alpha``, the PROMOTE allocation, see `online_fdr.Spending`); every other
  decision and the exploration are unadjusted, as in `off`.
* `full` (the default): the shared lifecycle budget of
  `online_fdr.Allocation`, an e-LOND discovery stream (FDR) and an
  alpha-spending promotion stream (FWER), with the exploration ledger
  anchored in the ledger home, so a fresh run directory or output folder
  continues the spent wealth instead of restoring it (`ledger.Anchor`).

`Account` keeps a mode's streams, and the register of the confirmation
folds opened, for one data identity in the ledger home, so the product
enforces the promotion budget and the single opening of each fold across
runs and processes.
"""

import abc
from collections.abc import Mapping
import dataclasses
from fractions import Fraction
import json
import logging
import os
from pathlib import Path
from typing import Any
from typing import ClassVar

from scmle.assurance.custody import manifest
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import anchor
from scmle.assurance.ledger.ledger import records
from scmle.assurance.ledger.online_fdr import streams
from scmle.assurance.ledger.online_fdr import tester
from scmle.contracts import errors
from scmle.contracts import signing

logger = logging.getLogger(__name__)

DEFAULT = "full"
# Promotion decisions go to the promotion stream, all others to discovery.
ROUTES: Mapping[str, str] = {streams.PROMOTION: streams.PROMOTION}
# The split manifest a charter run writes in its run directory
# (`Impounding.chronicle`); it names the registered data's content hash.
MANIFEST = "split_manifest.json"
# The account file in the identity's folder of the ledger home, and the kinds
# of its rows (`Account`).
BOOK = "book.jsonl"
OPEN = "open"
OPENING = "opening"
DECISION = "decision"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Budget:
    """The levels and declared horizons a mode builds its streams from.

    Attributes:
        discovery: Level of the non-promotion decisions: the FDR level in
            `full`, the level of each decision otherwise.
        promotion: Level of the promotion decisions.
        decisions: Declared number of non-promotion decisions, or None for
            the open-ended discount sequence.
        promotions: Declared number of promotion decisions, or None.
    """

    discovery: Any
    promotion: Any
    decisions: int | None = None
    promotions: int | None = None

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record, levels as exact ``"p/q"`` strings.

        Returns:
            The four fields.
        """
        return {
            "discovery": str(
                online_fdr.Tester.rational(self.discovery, "discovery")
            ),
            "promotion": str(
                online_fdr.Tester.rational(self.promotion, "promotion")
            ),
            "decisions": self.decisions,
            "promotions": self.promotions,
        }


class Book:
    """The decision streams of a mode without a shared FDR stream.

    Attributes:
        mode: The mode that routes each decision.
        rules: The rule of each stream, by stream name.
        states: The current state of each stream, by stream name.
    """

    def __init__(
        self, mode: "Mode", rules: Mapping[str, tester.Tester]
    ) -> None:
        """Creates the streams at their initial state.

        Args:
            mode: The mode the streams belong to.
            rules: The rule of each stream, by stream name.
        """
        self.mode = mode
        self.rules = dict(rules)
        self.states = {name: online_fdr.State() for name in rules}

    def decide(
        self, kind: str, evidence: tester.Evidence
    ) -> online_fdr.Verdict:
        """Decides one decision in the stream its mode routes it to.

        Args:
            kind: The decision kind (`promotion` or any other).
            evidence: Its p-value or e-value.

        Returns:
            The verdict. A decision its stream cannot fund is `exhausted`
            and logged by the rule.
        """
        stream = self.mode.route(kind)
        rule = self.rules[stream]
        step = rule.step(self.states[stream], evidence)
        self.states[stream] = step.state
        status = streams.RETAINED
        if step.rejected:
            status = streams.REJECTED
        if step.exhausted:
            status = streams.EXHAUSTED
        logger.info(
            "%s decision in the %s stream of the %s mode: %s at level %s",
            kind,
            stream,
            self.mode.name,
            status,
            step.level,
        )
        return online_fdr.Verdict(
            kind=kind,
            stream=stream,
            index=step.state.tests,
            status=status,
            step=step,
        )

    def remaining(self) -> dict[str, Fraction]:
        """Gives the level left in each stream.

        Returns:
            The share of each stream's level not yet assigned, by stream.
        """
        return {
            name: rule.remaining(self.states[name])
            for name, rule in self.rules.items()
        }


class Mode(abc.ABC):
    """One ledger mode: its decision streams and its exploration ledger.

    Every subclass registers itself under its `name`, in definition order.

    Attributes:
        name: The setting's value (`Config.mode`).
        exploration: The exploration rule the mode imposes, or None to keep
            the rule the specification or the charter names.
        kinds: Every registered mode class, by name.
    """

    name: ClassVar[str]
    exploration: ClassVar[str | None] = None
    kinds: ClassVar[dict[str, type["Mode"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a mode under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Mode.kinds[cls.name] = cls

    @classmethod
    def choose(cls, name: str) -> "Mode":
        """Builds the mode a setting names.

        Args:
            name: `off`, `decisions`, `promotion` or `full`.

        Returns:
            The mode.

        Raises:
            ConfigError: If no mode has that name.
        """
        kind = Mode.kinds.get(name)
        if kind is None:
            logger.debug("refusing the unknown ledger mode %r", name)
            raise errors.ConfigError(
                f"the ledger mode must be one of {tuple(Mode.kinds)}, not "
                f"{name!r}"
            )
        return kind()

    def rule(self, requested: str) -> str:
        """Gives the exploration rule of a charter run under this mode.

        Args:
            requested: The rule the run specification names.

        Returns:
            The rule the exploration ledger is opened with.
        """
        return requested if self.exploration is None else self.exploration

    def registry(
        self,
        folder: Path,  # noqa: ARG002 -- only `full` anchors; it overrides this with the same signature
    ) -> Path | None:  # handled: `full` overrides it to anchor
        """Gives the folder that anchors the exploration ledger, if any.

        Args:
            folder: The ledger home (`home.Home`).

        Returns:
            None: without a shared budget a run's ledger is its own.
        """
        return None

    def route(self, kind: str) -> str:
        """Names the stream a decision kind belongs to.

        Args:
            kind: The decision kind.

        Returns:
            `promotion` for promotion decisions, `discovery` otherwise.
        """
        return ROUTES.get(kind, streams.DISCOVERY)

    @abc.abstractmethod
    def book(self, budget: Budget) -> Book | online_fdr.Allocation:
        """Builds the decision streams of the mode.

        Args:
            budget: The levels and declared horizons of the streams.

        Returns:
            An object whose `decide(kind, evidence)` returns an
            `online_fdr.Verdict` and whose `remaining()` gives the level left
            in each stream.
        """


class Off(Mode):
    """No correction: unadjusted p-value tests and an unanchored ledger."""

    name = "off"
    exploration = online_fdr.UNADJUSTED

    def book(self, budget: Budget) -> Book:
        """Builds an unadjusted p-value test for each stream.

        Args:
            budget: The levels of the streams; the horizons are unused.

        Returns:
            The streams.
        """
        return Book(
            self,
            {
                streams.DISCOVERY: online_fdr.Unadjusted(budget.discovery),
                streams.PROMOTION: online_fdr.Unadjusted(budget.promotion),
            },
        )


class Decisions(Mode):
    """A valid e-value per decision and no shared budget."""

    name = "decisions"
    exploration = online_fdr.SEPARATE

    def book(self, budget: Budget) -> Book:
        """Builds a per-decision e-value test for each stream.

        Args:
            budget: The levels of the streams; the horizons are unused.

        Returns:
            The streams; every decision is tested alone at its level.
        """
        return Book(
            self,
            {
                streams.DISCOVERY: online_fdr.Separate(budget.discovery),
                streams.PROMOTION: online_fdr.Separate(budget.promotion),
            },
        )


class Promotion(Mode):
    """Only promotion shares a budget: PROMOTE-style alpha-spending."""

    name = "promotion"
    exploration = online_fdr.UNADJUSTED

    def book(self, budget: Budget) -> Book:
        """Builds the promotion stream and unadjusted tests for the rest.

        Args:
            budget: The levels and the declared number of promotions.

        Returns:
            An alpha-spending promotion stream with ``gamma`` derived from
            the declared promotions, and unadjusted tests for the other
            decisions.
        """
        return Book(
            self,
            {
                streams.DISCOVERY: online_fdr.Unadjusted(budget.discovery),
                streams.PROMOTION: online_fdr.Spending(
                    budget.promotion, tester.Discount(horizon=budget.promotions)
                ),
            },
        )


class Full(Mode):
    """The shared lifecycle budget: e-LOND discovery, spending promotion."""

    name = "full"

    def registry(self, folder: Path) -> Path:
        """Anchors the exploration ledger in the ledger home.

        Args:
            folder: The ledger home (`home.Home`).

        Returns:
            `folder`, so a fresh run directory continues the wealth.
        """
        return folder

    def book(self, budget: Budget) -> online_fdr.Allocation:
        """Builds the two streams of the shared lifecycle budget.

        Args:
            budget: The levels and declared horizons of both streams.

        Returns:
            The allocation: e-LOND over the discovery decisions and
            alpha-spending over the promotions.
        """
        return online_fdr.Allocation.declare(
            budget.discovery,
            budget.promotion,
            budget.decisions,
            budget.promotions,
            online_fdr.ELOND,
        )


class Row:
    """One kind of account row, replayed into the account that reads it.

    Every subclass registers itself under its `kind`; a row of a kind no
    subclass names changes nothing when it is replayed.

    Attributes:
        kind: The row's ``kind`` field.
        kinds: Every registered row class, by kind.
    """

    kind: ClassVar[str] = ""
    kinds: ClassVar[dict[str, type["Row"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a row kind.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Row.kinds[cls.kind] = cls

    @classmethod
    def pick(cls, kind: object) -> "Row":
        """Builds the row of a stored kind.

        Args:
            kind: The stored row's ``kind`` field.

        Returns:
            The registered row of that kind, or a base row that replays
            nothing.
        """
        found = Row.kinds.get(kind) if isinstance(kind, str) else None
        return (found or Row)()

    def replay(  # handled: a row of an unregistered kind changes nothing
        self,
        account: "Account",
        body: Any,
    ) -> None:
        """Replays the row's content into the account.

        Args:
            account: The account being read.
            body: The row's content.
        """


class Open(Row):
    """The first row: the mode and the budget the account was opened under."""

    kind = OPEN

    def replay(self, account: "Account", body: Any) -> None:
        """Checks that the account is read under its own mode and budget.

        Args:
            account: The account being read.
            body: The ``open`` row's content.

        Raises:
            LedgerError: If the account was opened under another mode or
                budget (logged).
        """
        if body == account.header():
            return
        logger.error(
            "refusing the account %s: it was opened as %s, not %s",
            account.path,
            body,
            account.header(),
        )
        raise records.LedgerError(
            f"the account {account.path} was opened under mode and budget "
            f"{body}; another mode or budget cannot restore its level"
        )


class Opening(Row):
    """A confirmation fold opened for a frozen candidate."""

    kind = OPENING

    def replay(self, account: "Account", body: Any) -> None:
        """Records the fold as opened for its candidate.

        Args:
            account: The account being read.
            body: The ``opening`` row's content.
        """
        account.opened[str(body["fold"])] = str(body["candidate"])


class Decision(Row):
    """A decision decided in the mode's streams."""

    kind = DECISION

    def replay(self, account: "Account", body: Any) -> None:
        """Replays a stored decision through the account's streams.

        Args:
            account: The account being read.
            body: The ``decision`` row's content.

        Raises:
            LedgerError: If the replayed status or level differs.
        """
        evidence = online_fdr.Evidence(**body["evidence"])
        verdict = account.book.decide(str(body["kind"]), evidence)
        replayed = (verdict.status, str(verdict.step.level))
        if replayed != (body["status"], body["level"]):
            raise records.LedgerError(
                f"the account {account.path} replays a decision as "
                f"{replayed}, not as stored ({body['status']}, "
                f"{body['level']})"
            )
        if body.get("fold") is not None:
            account.decided.add(str(body["fold"]))


class Account:
    """A mode's decision streams and opened folds for one data identity.

    The account lives in the identity's folder of the ledger home
    (`home.Home`, beside the anchored exploration ledger) as a hash-chained
    file of ``open``, ``opening`` and ``decision`` rows. Opening it replays
    every decision through the mode's streams (`Mode.book`), so every run
    and process that decides for this data reads the same remaining budget,
    and a fold of the confirmation set opened once is never opened again.
    The first row fixes the mode and the budget, so switching either is
    refused and cannot restore the level spent. Threat model: that of
    `ledger.Anchor` (the product's API and the configured ledger home).

    Attributes:
        mode: The ledger mode.
        budget: The levels and horizons of its streams.
        path: The account file.
        book: The mode's streams, at the state the rows leave.
        rows: The rows read or written, in order.
        opened: The candidate each opened fold was opened for, by fold.
        decided: The folds whose promotion decision is recorded.
    """

    def __init__(self, mode: Mode, budget: Budget, path: Path) -> None:
        """Binds an empty account; use `open` to read or start one.

        Args:
            mode: The ledger mode.
            budget: The levels and horizons of its streams.
            path: The account file.
        """
        self.mode = mode
        self.budget = budget
        self.path = path
        self.book = mode.book(budget)
        self.rows: list[dict[str, Any]] = []
        self.opened: dict[str, str] = {}
        self.decided: set[str] = set()

    @classmethod
    def open(
        cls, home: str | Path, identity: str, mode: Mode, budget: Budget
    ) -> "Account":
        """Opens the account of a data identity, creating it on first use.

        Args:
            home: The ledger home (`home.Home.locate`).
            identity: The data identity (`ledger.Anchor.identify`).
            mode: The ledger mode.
            budget: The levels and horizons of its streams.

        Returns:
            The account, its streams replayed from every recorded decision.

        Raises:
            LedgerError: If the file is not a valid chain, a replayed
                decision differs from the recorded one, or the account was
                opened under another mode or budget (logged).
        """
        account = cls(mode, budget, Path(home) / identity / BOOK)
        if not account.path.exists():
            account.append(OPEN, account.header())
            return account
        lines = account.path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise records.LedgerError(
                    f"account row {index} of {account.path} is not JSON"
                ) from error
            account.ingest(row)
        return account

    @classmethod
    def identify(cls, directory: str | Path, target: str, task: str) -> str:
        """Reads the data identity of a charter run from its run directory.

        Args:
            directory: The run directory, holding the split manifest.
            target: Name of the target column.
            task: The resolved task's value (`tasks.Task.value`).

        Returns:
            The identity (`ledger.Anchor.identify`) of the registered data
            the run's split manifest names.

        Raises:
            ArtifactError: If the manifest was edited. A missing manifest
                (not a charter run) raises `FileNotFoundError`.
        """
        record = json.loads((Path(directory) / MANIFEST).read_text("utf-8"))
        split = manifest.Manifest.decode(record)
        return anchor.Anchor.identify(split.digests.data, target, task)

    def header(self) -> dict[str, Any]:
        """Builds the body of the ``open`` row.

        Returns:
            The mode's name and the encoded budget.
        """
        return {"mode": self.mode.name, "budget": self.budget.encode()}

    def append(self, kind: str, body: dict[str, Any]) -> None:
        """Chains a row and appends it to the file, flushed to disk.

        Args:
            kind: `open`, `opening` or `decision`.
            body: The row's JSON-ready content.
        """
        head = self.rows[-1]["hash"] if self.rows else records.GENESIS
        content = {"seq": len(self.rows), "kind": kind}
        content.update(body=body, prev=head)
        row = {**content, "hash": signing.Signer.digest(content)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.rows.append(row)

    def ingest(self, row: Mapping[str, Any]) -> None:
        """Checks one stored row against the chain and replays it.

        Args:
            row: The row.

        Raises:
            LedgerError: On a broken link, a first row that is not the
                ``open`` row of this mode and budget, or a decision whose
                replay differs from the stored one.
        """
        content = {key: row.get(key) for key in ("seq", "kind", "body", "prev")}
        head = self.rows[-1]["hash"] if self.rows else records.GENESIS
        if (
            content["seq"] != len(self.rows)
            or content["prev"] != head
            or row.get("hash") != signing.Signer.digest(content)
        ):
            raise records.LedgerError(
                f"the account {self.path} is broken at row {len(self.rows)}"
            )
        kind, body = content["kind"], content["body"]
        if (kind == OPEN) != (not self.rows):
            raise records.LedgerError(
                f"the account {self.path} must start with one 'open' row"
            )
        Row.pick(kind).replay(self, body)
        self.rows.append(dict(row))

    def decide(
        self,
        kind: str,
        evidence: tester.Evidence,
        fold: str | None = None,
        candidate: str | None = None,
    ) -> online_fdr.Verdict:
        """Decides one decision in its stream and records it.

        Args:
            kind: The decision kind (`promotion`, `leakage`, `drift` ...).
            evidence: Its p-value or e-value.
            fold: The confirmation fold the evidence came from, or None.
            candidate: The frozen candidate decided on, or None.

        Returns:
            The verdict: `rejected`, `retained` or `exhausted`.

        Raises:
            LeakageError: If `fold` already gave a decision (logged).
        """
        if fold is not None and fold in self.decided:
            logger.error(
                "refusing a %s decision on decided fold %s", kind, fold
            )
            raise errors.LeakageError(
                f"confirmation fold {fold} already gave its decision"
            )
        verdict = self.book.decide(kind, evidence)
        self.append(
            DECISION,
            {
                "kind": kind,
                "evidence": {"p": evidence.p, "e": evidence.e},
                "status": verdict.status,
                "level": str(verdict.step.level),
                "fold": fold,
                "candidate": candidate,
            },
        )
        if fold is not None:
            self.decided.add(fold)
        return verdict

    def unseal(self, fold: str, candidate: str) -> None:
        """Records that a fold is opened for a frozen candidate, once.

        Call it before any evidence on the fold exists; `promote` then
        decides on it.

        Args:
            fold: The confirmation fold.
            candidate: Hash of the frozen candidate the fold is opened for.

        Raises:
            LeakageError: If the fold was opened before (logged).
        """
        owner = self.opened.get(fold)
        if owner is not None:
            logger.error(
                "refusing to open fold %s for %s: it was opened for %s",
                fold,
                candidate,
                owner,
            )
            raise errors.LeakageError(
                f"confirmation fold {fold} was already opened for candidate "
                f"{owner}; a fold is opened once"
            )
        self.append(OPENING, {"fold": fold, "candidate": candidate})
        self.opened[fold] = candidate

    def promote(
        self, candidate: str, fold: str, evidence: tester.Evidence
    ) -> online_fdr.Verdict:
        """Decides whether a frozen candidate is promoted on a named fold.

        The fold is opened for the candidate first when it was not yet
        (`unseal`). The decision goes to the mode's promotion stream, so it
        spends the promotion budget every earlier run of this data spent.

        Args:
            candidate: Hash of the frozen candidate.
            fold: The confirmation fold its evidence comes from.
            evidence: The candidate's p-value or e-value on that fold.

        Returns:
            The verdict: `rejected` (promoted), `retained` or `exhausted`.

        Raises:
            LeakageError: If the fold was opened for another candidate or
                already decided (`decide`); logged.
        """
        if fold not in self.opened:
            self.unseal(fold, candidate)
        owner = self.opened[fold]
        if owner != candidate:
            logger.error(
                "refusing the promotion of %s on fold %s: it belongs to %s",
                candidate,
                fold,
                owner,
            )
            raise errors.LeakageError(
                f"confirmation fold {fold} was opened for candidate {owner}"
            )
        return self.decide(streams.PROMOTION, evidence, fold, candidate)

    def remaining(self) -> dict[str, Fraction]:
        """Gives the level left in each stream.

        Returns:
            The share of each stream's level not yet assigned, by stream.
        """
        return self.book.remaining()
