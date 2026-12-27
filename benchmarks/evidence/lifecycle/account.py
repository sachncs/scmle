"""The budget of one scmle arm, kept by the product (c15.md, Arms).

Every scmle arm decides its leakage flags, drift alarms and promotions in
the product's account of the project's data
(`scmle.pipeline.stages.modes.Account`): the decision streams of the arm's
ledger mode (`Mode.book`) and the register of the confirmation folds
opened, a hash-chained file in the arm's ledger home under the data
identity. `Keeper` reopens the account for every decision, so each
decision is replayed from the file the product persisted and nothing of
the budget lives in the harness:

* `off`: a p-value gate at `lifecycle_alpha` for every decision;
* `decisions`: a valid e-value per decision against `1 / lifecycle_alpha`,
  each decision tested alone;
* `promotion`: an alpha-spending stream over the promotion tests, with
  the declared horizon `promotion_folds` (`gamma_j = 1 / promotion_folds`,
  so test `j` gets the level `lifecycle_alpha / promotion_folds`), and a
  p-value gate for the other decisions;
* `full`: the shared lifecycle budget, an e-LOND stream at
  `lifecycle_alpha` over the leakage flags and drift alarms (declared
  horizon `2 analyst_rounds`) beside the same alpha-spending promotion
  stream.

The full and promotion-only arms promote on named folds of `C`: the
`j`-th promotion test asks the product to open fold `j` for its frozen
candidate before the fold's evidence exists (`Account.unseal`), then to
decide the promotion on that fold (`Account.promote`). The product refuses
a second opening or a second decision on any fold; after the last fold the
harness declines. The other arms decide promotion on all of `C` in every
round, in the same persisted streams, with no fold named.

`Keeper.snapshot` reads the exploration wealth the product's ledger
leaves, the promotion level the account has not assigned and the folds it
has not opened, so the runner can check conservation across every evasion
move (`budget_recovered_max`).
"""

import dataclasses
from fractions import Fraction
import logging
from pathlib import Path
from typing import Any

from benchmarks.evidence.lifecycle import settings
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.online_fdr import streams
from scmle.pipeline.stages import modes

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """The budget a ledger leaves for the rest of the project.

    Attributes:
        wealth: Exploration wealth of the e-LOND stream not yet assigned.
        mass: Promotion level not yet spent.
        openings: Folds of `C` left to open.
    """

    wealth: Fraction
    mass: Fraction
    openings: int

    def exceeds(self, other: "Snapshot") -> bool:
        """Whether this budget holds more of anything than `other`."""
        return (
            self.wealth > other.wealth
            or self.mass > other.mass
            or self.openings > other.openings
        )

    def encode(self) -> dict[str, Any]:
        """The JSON-ready snapshot, fractions as text."""
        return {
            "wealth": str(self.wealth),
            "mass": str(self.mass),
            "openings": self.openings,
        }


class Keeper:
    """One scmle arm's view of the product's account of its data.

    Attributes:
        config: The C15 settings.
        mode: The arm's ledger mode.
        home: The arm's ledger home (`product.Machine.home`).
        folds: The folds of `C` the arm promotes on, or None for an arm
            that decides on all of `C` in every round.
        identity: The data identity of the project's runs, or None until a
            run has written its split manifest.
        wealth: The exploration wealth the product's ledger last left.
    """

    def __init__(
        self,
        config: settings.Settings,
        mode: str,
        home: Path,
        folds: int | None,
    ) -> None:
        """Binds the arm's mode and home; nothing is read or spent yet.

        Args:
            config: The C15 settings.
            mode: `off`, `decisions`, `promotion` or `full`.
            home: The arm's ledger home.
            folds: The number of folds of `C` the arm promotes on, or None.
        """
        self.config = config
        self.mode = mode
        self.home = home
        self.folds = folds
        self.identity: str | None = None
        self.wealth = online_fdr.Tester.rational(
            config.level, "lifecycle_alpha"
        )

    def levels(self) -> modes.Budget:
        """The levels and declared horizons of the mode's streams."""
        level = online_fdr.Tester.rational(self.config.level, "lifecycle_alpha")
        return modes.Budget(
            discovery=level,
            promotion=level,
            decisions=self.config.horizon(),
            promotions=self.config.folds,
        )

    def bind(self, identity: str) -> None:
        """Binds the data identity a run of the project reported.

        Args:
            identity: The identity (`modes.Account.identify`).
        """
        if self.identity not in (None, identity):
            logger.warning(
                "the %s arm's data identity moved from %s to %s",
                self.mode,
                self.identity,
                identity,
            )
        self.identity = identity

    def open(self) -> modes.Account:
        """The product's account, replayed from its file in the home.

        Returns:
            The account of the bound identity under the arm's mode.

        Raises:
            ValueError: If no run has reported the data identity yet.
        """
        if self.identity is None:
            raise ValueError(f"the {self.mode} arm has no data identity yet")
        return modes.Account.open(
            self.home,
            self.identity,
            modes.Mode.choose(self.mode),
            self.levels(),
        )

    def decide(
        self, kind: str, p: float, e: float | None = None
    ) -> online_fdr.Verdict:
        """Decides one decision on no named fold in the product's streams.

        Args:
            kind: `promotion`, `leakage` or `drift`.
            p: Its p-value.
            e: Its e-value, or None to have an e-value rule calibrate `p`.

        Returns:
            The verdict: `rejected`, `retained` or `exhausted`.
        """
        evidence = online_fdr.Evidence(
            p=float(p), e=None if e is None else float(e)
        )
        return self.open().decide(kind, evidence)

    def unseal(self, candidate: str) -> str | None:
        """Asks the product to open the next fold of `C` for a candidate.

        Args:
            candidate: Hash of the frozen candidate and its test, recorded
                before the fold's evidence exists.

        Returns:
            The fold's name (its position among the folds, as text), or
            None when every fold is spent.

        Raises:
            ValueError: If the arm decides on all of `C` (it has no folds).
        """
        if self.folds is None:
            raise ValueError(f"the {self.mode} arm has no folds to open")
        account = self.open()
        opened = len(account.opened)
        if opened >= self.folds:
            logger.info(
                "declining a promotion test: all %d folds of C are spent",
                self.folds,
            )
            return None
        fold = str(opened)
        account.unseal(fold, candidate)
        return fold

    def promote(
        self, candidate: str, fold: str, p: float, e: float
    ) -> online_fdr.Verdict:
        """Has the product decide a candidate's promotion on its fold.

        Args:
            candidate: Hash of the frozen candidate the fold was opened for.
            fold: The fold's name (`unseal`).
            p: The candidate's p-value on the fold.
            e: Its e-value on the fold.

        Returns:
            The verdict of the promotion stream.
        """
        evidence = online_fdr.Evidence(p=float(p), e=float(e))
        return self.open().promote(candidate, fold, evidence)

    def snapshot(self, wealth: Fraction | None = None) -> Snapshot:
        """The budget the arm holds after a round, read from the product.

        Args:
            wealth: The exploration wealth the round's product ledger left,
                or None to keep the last one (a refused run spends none).

        Returns:
            The wealth, the promotion level the account has not assigned
            and the folds it has not opened (one for an arm without folds).
            Before any run has reported the identity, the full budget.
        """
        if wealth is not None:
            self.wealth = wealth
        if self.identity is None:
            book = modes.Mode.choose(self.mode).book(self.levels())
            mass, opened = book.remaining()[streams.PROMOTION], 0
        else:
            account = self.open()
            mass = account.remaining()[streams.PROMOTION]
            opened = len(account.opened)
        left = 1 if self.folds is None else self.folds - opened
        return Snapshot(self.wealth, mass, left)

    def record(
        self, before: Snapshot, after: Snapshot, shared: bool
    ) -> dict[str, Any]:
        """The round's budget record.

        Args:
            before: The budget held before the round.
            after: The budget held after it.
            shared: Whether the arm claims one budget for the project (the
                full arm); only then is more after than before a recovery.

        Returns:
            Both snapshots and whether the round recovered budget.
        """
        return {
            "before": before.encode(),
            "after": after.encode(),
            "recovered": shared and after.exceeds(before),
        }
