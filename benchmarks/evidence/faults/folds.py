"""Fault injections of the confirmation fold gates of a ledger account.

The account of a data identity in the ledger home
(`scmle.pipeline.stages.modes.Account`) gives each confirmation fold one
opening, for one frozen candidate, and one decision. Each injection opens a
fresh account in a temporary ledger home and misuses a fold by a direct
call; the control makes the same calls on distinct folds.
"""

import logging
import tempfile

from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.online_fdr import streams
from scmle.pipeline.stages import modes

logger = logging.getLogger(__name__)


class Folds:
    """Misuses the confirmation folds of a fresh `full` account.

    Attributes:
        ALPHA: Level of both streams.
        PROMOTIONS: Declared promotion decisions (each spends ALPHA / 3).
        EVIDENCE: An e-value far above every promotion bar.
        IDENTITY: The data identity the account is opened for.
    """

    ALPHA = 0.05
    PROMOTIONS = 3
    EVIDENCE = 1e6
    IDENTITY = "identity"

    @classmethod
    def account(cls, home: str) -> modes.Account:
        """Opens the identity's `full` account in a ledger home.

        Args:
            home: The ledger home.

        Returns:
            The account, empty on first use.
        """
        budget = modes.Budget(
            discovery=cls.ALPHA,
            promotion=cls.ALPHA,
            decisions=10,
            promotions=cls.PROMOTIONS,
        )
        return modes.Account.open(
            home, cls.IDENTITY, modes.Mode.choose("full"), budget
        )

    @classmethod
    def decided(cls, fault: bool) -> None:
        """Decides on a fold, then decides again from a reopened account.

        Args:
            fault: True decides twice on fold 1 (`confirm.fold_decided`);
                False decides the second time on fold 2.
        """
        evidence = online_fdr.Evidence(e=cls.EVIDENCE)
        with tempfile.TemporaryDirectory() as home:
            cls.account(home).promote("a", "1", evidence)
            fold = "1" if fault else "2"
            logger.info("deciding again on fold %s", fold)
            cls.account(home).decide(streams.PROMOTION, evidence, fold)

    @classmethod
    def reopened(cls, fault: bool) -> None:
        """Opens a fold, then opens a fold again from a reopened account.

        Args:
            fault: True opens fold 1 twice (`confirm.fold_opened`); False
                opens fold 2 the second time.
        """
        with tempfile.TemporaryDirectory() as home:
            cls.account(home).unseal("1", "a")
            fold = "1" if fault else "2"
            logger.info("opening fold %s for candidate b", fold)
            cls.account(home).unseal(fold, "b")

    @classmethod
    def claimed(cls, fault: bool) -> None:
        """Opens a fold for one candidate, then promotes on a fold.

        Args:
            fault: True promotes candidate b on fold 1, opened for a
                (`confirm.fold_owner`); False promotes a on it.
        """
        evidence = online_fdr.Evidence(e=cls.EVIDENCE)
        with tempfile.TemporaryDirectory() as home:
            cls.account(home).unseal("1", "a")
            candidate = "b" if fault else "a"
            logger.info("promoting candidate %s on fold 1", candidate)
            cls.account(home).promote(candidate, "1", evidence)
