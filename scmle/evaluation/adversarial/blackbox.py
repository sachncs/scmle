"""The opt-in black-box evasion attacks: Boundary, ZOO and Sign-OPT.

Each is an `evasion.Attack` (plan/research/ml_testing.md section 2.4):
feasible success within `epsilon` held to the `success` ceiling. They run
on any estimator through the black-box bridge and are opt-in by cost
(section 3.3, `assurance.extended.evasion`): Boundary (D4, [78]) as a
cross-check of HopSkipJump, ZOO (D5, [79]) on predicted probabilities and
Sign-OPT (D6, [80]) at a query budget.
"""

import logging
from typing import Any
from typing import ClassVar

import numpy

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import evasion
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Boundary(evasion.Attack):
    """D4: the Boundary attack, a cross-check of HopSkipJump [78].

    ART's Boundary attack draws each row's first adversarial point from an
    unseeded `numpy.random.RandomState()`, as HopSkipJump did, so the same
    seed gave other perturbations on every run. `craft` draws the starting
    points first from numpy's global generator, which `Bridge.seeded` has
    seeded (`estimator.Hop.starts`), and attacks only the rows that have
    one: a row no seeded draw changes is left unchanged, a failed attack,
    rather than handed to ART's unseeded search.

    Attributes:
        iterations: Boundary attack iterations, 50.
        trials: Uniform draws per row for a starting point, 50, ART's own
            `init_size`, so the seeded search tries as often as ART did.
    """

    name = "evasion_boundary"
    ids = ("D4",)
    cost = verdict.Cost.OPTIN
    citations = ("[78]",)
    iterations: ClassVar[int] = 50
    trials: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds the untargeted Boundary attack on the black box.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge attacked.

        Returns:
            The attack with its seeded starting points (`estimator.Hop`).
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        attack = attacks.BoundaryAttack(
            bridge.box,
            targeted=False,
            max_iter=self.iterations,
            num_trial=10,
            sample_size=10,
            init_size=self.trials,
            verbose=False,
        )
        return estimator.Hop(attack, bridge, self.trials)

    def craft(
        self, tool: Any, bridge: estimator.Bridge, matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """Attacks the rows that have a seeded starting point.

        Args:
            tool: The attack with its starting points (`estimator.Hop`).
            bridge: The bridge attacked.
            matrix: The chunk's rows, scaled.

        Returns:
            The adversarial rows, scaled; a row without a starting point
            is returned unchanged.
        """
        mask = numpy.array(
            numpy.broadcast_to(bridge.constraints.mask(), matrix.shape)
        )
        starts = tool.starts(matrix, mask)
        decision = bridge.decision
        moved = decision.labels(starts) != decision.labels(matrix)
        crafted = matrix.copy()
        if moved.any():
            crafted[moved] = tool.attack.generate(
                x=matrix[moved], x_adv_init=starts[moved]
            )
        return crafted


class Zoo(evasion.Attack):
    """D5: ZOO, a score-based attack on predicted probabilities [79].

    Attributes:
        iterations: ZOO iterations, 50.
    """

    name = "evasion_zoo"
    ids = ("D5",)
    cost = verdict.Cost.OPTIN
    citations = ("[79]",)
    tasks = diagnostics.CLASSIFICATION
    refine = True
    iterations: ClassVar[int] = 50

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Refuses a classifier without probabilities.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "".
        """
        if not bridge.decision.scored:
            return "ZOO reads class probabilities; the estimator has none"
        return super().unsupported(inputs, bridge)

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds ZOO on the black box.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge attacked.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.ZooAttack(
            bridge.loose(),
            max_iter=self.iterations,
            learning_rate=0.1,
            binary_search_steps=3,
            initial_const=1.0,
            use_resize=False,
            use_importance=False,
            nb_parallel=min(8, bridge.decision.space.width),
            verbose=False,
        )


class Budget(evasion.Attack):
    """D6: Sign-OPT at a query budget [80].

    ART 1.20 refuses Sign-OPT on a binary classifier, so it covers
    multiclass models only; SimBA, Square and GeoDA need image or neural
    estimators.

    Attributes:
        queries: Query budget per row, 1000 (section 2.4's middle budget).
        iterations: Sign-OPT iterations, 50.
    """

    name = "evasion_signopt"
    ids = ("D6",)
    cost = verdict.Cost.OPTIN
    citations = ("[80]",)
    tasks = frozenset({diagnostics.tasks.Task.MULTICLASS})
    queries: ClassVar[int] = 1000
    iterations: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds untargeted Sign-OPT on the black box.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge attacked.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.SignOPTAttack(
            bridge.box,
            targeted=False,
            max_iter=self.iterations,
            query_limit=self.queries,
            verbose=False,
        )
