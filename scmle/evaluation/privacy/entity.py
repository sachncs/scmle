"""G9: membership inference at the level of an entity, not a row.

When rows depend on each other (repeated measures of a patient, a panel,
a user's sessions), row-level protection can leave the entity exposed:
the mean membership signal over an entity's rows separates member
entities from non-member entities better than any single row does
(plan/research/ml_testing.md section 2.7, G9; Humphries et al. [114]).
`Entity` scores every row by the task's membership signal
(`membership.Signal`), averages it per entity, and bootstraps the AUC of
member entities (in the development rows) against non-member entities
(only in the evaluation rows) by resampling entities. Opt-in by cost
(section 3.3, `assurance.extended.privacy`).
"""

import logging
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import separation

logger = logging.getLogger(__name__)


class Entity(membership.Attack):
    """G9: the entity-mean membership attack under dependent rows.

    The entity column is the one the run groups its rows by (the
    evaluation rows' `groups`), read in the development rows too. Entities
    in the development rows are members; entities seen only in the
    evaluation rows are non-members (a group split keeps the two apart; an
    entity on both sides is a member and its evaluation rows are left
    out). The entity AUC is bootstrapped over entities and held to the
    membership `leak` bar, and the TPR at `fpr` to its bar, as the row
    attacks are (`membership.Attack.judge`); the row-level AUC is G1's.

    Attributes:
        entities: Fewest member and non-member entities, 10 each.
            Derivation: the exact Mann-Whitney test of 10 against 10
            first falls below a one-sided p of 0.05 at an AUC of 0.74
            (P(U >= 74) = 0.045); with fewer entities only a near-perfect
            separation could show a leak beyond the 0.60 bar.
    """

    name = "entity_membership"
    ids = ("G9",)
    cost = verdict.Cost.OPTIN
    citations = ("[114]",)
    passes = 2.0
    entities: ClassVar[int] = 10

    def attack(self, inputs: diagnostics.Input) -> separation.Membership:
        """Scores every row, then averages the signal per entity.

        Args:
            inputs: The fitted model, its development rows and labels, and
                the evaluation rows with their entity groups.

        Returns:
            The mean signal of each member and each non-member entity.

        Raises:
            Halt: Unassessable without entity groups in both row sets or
                with too few entities on either side.
        """
        reference, labels = self.development(inputs)
        signal = self.signal(inputs)
        groups = inputs.groups
        column = None if groups is None else groups.name
        if groups is None or column not in reference:
            raise membership.Halt(
                self.refuse(
                    "no entity column: G9 needs the column the rows are "
                    "grouped by, in the development rows as well"
                )
            )
        fresh = ~groups.isin(set(reference[column].dropna())).to_numpy()
        members = self.means(signal.score(reference, labels), reference[column])
        outside = signal.score(inputs.features, inputs.target)
        others = self.means(outside[fresh], groups[fresh])
        if min(len(members), len(others)) < self.entities:
            raise membership.Halt(
                self.refuse(
                    f"{len(members)} member and {len(others)} non-member "
                    f"entities: fewer than {self.entities} on a side",
                    {"members": len(members), "nonmembers": len(others)},
                )
            )
        logger.debug(
            "entity attack over %d and %d entities", len(members), len(others)
        )
        return separation.Membership.of(members, others)

    @staticmethod
    def means(scores: numpy.ndarray, entities: pandas.Series) -> numpy.ndarray:
        """The mean finite signal of each entity.

        Args:
            scores: One signal per row.
            entities: The entity of each row.

        Returns:
            One mean per entity with a finite score.
        """
        values = numpy.asarray(scores, float)
        frame = pandas.DataFrame(
            {"score": values, "entity": entities.to_numpy()}
        )
        frame = frame[numpy.isfinite(frame["score"]) & frame["entity"].notna()]
        return frame.groupby("entity")["score"].mean().to_numpy()
