"""Evasion attacks on a fitted model, each ending in a holistic verdict.

Every attack of plan/research/ml_testing.md section 2.4 that ART 1.20 runs
on scmle's estimators is an `Attack`: it picks target rows (correctly
classified, or every row of a thresholded decision), crafts adversarial
rows in the scaled space through the `estimator.Bridge`, passes them
through the D8 feasibility filter [82] [83] (`constraints.Constraints`) and
counts a success only for a feasible row that changes the decision within
`epsilon` (L-infinity, in standard deviations). The raw success count and
the rows the filter excluded come first in the detail.

Black-box attacks run on any estimator: HopSkipJump (D3, [77]), Boundary
(D4, [78]), ZOO (D5, [79]), Sign-OPT (D6, [80]) and the decision-tree
attack (D1, [74]). `Excess` (D3 with D8 and D17) is the default-suite test:
a budgeted HopSkipJump on a capped sample, held against random noise of
the same norm [84]; `Transfer` (D16, [74]) does the same with PGD on a
logistic surrogate. The gradient attacks are in `gradient`, the
certificates in `certify`.
"""

import abc
import functools
import logging
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import noise
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Most target rows of the budgeted black-box evasion of every project
# (decision L6: `Excess`, `Branch`). Derivation: section 2.4 budgets a
# mid-cost attack at 200 rows x 1k queries; a quarter of the rows at 200
# queries (`Excess.queries`) is 10^4 queries, the mid cost class.
CAP = 50


class Attack(probe.Probe):
    """An evasion attack held to a ceiling on its feasible success rate.

    An intermediate base: a subclass builds its ART attack in `prepare`
    and may override `craft`, `unsupported` and `judge`.

    Attributes:
        epsilon: L-infinity budget in standard deviations, 0.1.
            Derivation: section 2.4 sets the default budget to the declared
            measurement-noise SD, otherwise 0.1 SD.
        success: Ceiling on the feasible attack success rate among target
            rows, 0.5, read on its Clopper-Pearson lower bound. Derivation:
            the D3 rule fails when robust accuracy falls below a declared
            `robust`; until one is declared, 0.5 relative robust accuracy
            is the default: an attack inside measurement noise that flips
            more than half the correct decisions leaves no accuracy claim
            standing. Kept as a variable.
        sample: The most target rows, 100. Derivation: section 2.4 budgets
            mid-cost attacks at 200 rows x 1k queries; half the rows keeps
            the Clopper-Pearson half-width near 0.1 at a rate of 0.5.
        chunk: Rows per unit of work between deadline checks, 10.
        masked: Whether the ART attack takes the immutable-column mask.
        refine: Whether each adversarial row is pulled back along its
            segment to the nearest point that still changes the decision
            (`shrink`), for attacks that overshoot (DeepFool and
            LowProFool on probability outputs, ZOO, Carlini-Wagner).
        halvings: Bisection steps of `shrink`, 12. Derivation: the
            segment is resolved to 1/4096 of its length, so a 4 SD
            overshoot is pulled back to within 0.001, one hundredth of the
            default `epsilon`.
    """

    axis = verdict.Axis.EVASION
    tasks = decisions.DECIDED
    family = "evasion"
    correction = verdict.Correction.HOLM
    fixed = 1.0
    units = 10
    epsilon: ClassVar[float] = 0.1
    success: ClassVar[float] = 0.5
    sample: ClassVar[int] = 100
    chunk: ClassVar[int] = 10
    masked: ClassVar[bool] = False
    refine: ClassVar[bool] = False
    halvings: ClassVar[int] = 12

    @abc.abstractmethod
    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds the ART attack once per assessment.

        Args:
            inputs: The evaluation data.
            bridge: The bridge attacked.

        Returns:
            The attack object `craft` uses.
        """

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Why this attack cannot run on the bridge, if it cannot.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "" when it can run.
        """
        del inputs
        return bridge.decision.problem()

    def craft(
        self, tool: Any, bridge: estimator.Bridge, matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """Crafts adversarial rows for a chunk of target rows.

        Args:
            tool: What `prepare` built.
            bridge: The bridge attacked.
            matrix: The chunk's rows, scaled.

        Returns:
            The adversarial rows, scaled.
        """
        if self.masked:
            mask = numpy.broadcast_to(bridge.constraints.mask(), matrix.shape)
            return tool.generate(x=matrix, mask=numpy.array(mask))
        return tool.generate(x=matrix)

    def shrink(
        self,
        bridge: estimator.Bridge,
        matrix: numpy.ndarray,
        crafted: numpy.ndarray,
    ) -> numpy.ndarray:
        """Pulls adversarial rows back to the nearest flip on their segment.

        Bisects the segment from each row to its adversarial row, keeping
        the feasible (repaired) point closest to the row that still
        changes the decision. Rows the attack did not flip are returned
        unchanged.

        Args:
            bridge: The bridge attacked.
            matrix: The rows, scaled.
            crafted: The attack's rows for them.

        Returns:
            The refined adversarial rows.
        """
        rules, decision = bridge.constraints, bridge.decision
        clean = decision.labels(matrix)
        delta = crafted - matrix
        flips = decision.labels(rules.repair(matrix, crafted)) != clean
        low = numpy.zeros(len(matrix))
        high = numpy.ones(len(matrix))
        for step in range(self.halvings):  # noqa: B007 -- one bisection per step
            middle = (low + high) / 2
            point = rules.repair(matrix, matrix + middle[:, None] * delta)
            changed = decision.labels(point) != clean
            high = numpy.where(changed, middle, high)
            low = numpy.where(changed, low, middle)
        pulled = matrix + high[:, None] * delta
        return numpy.where(flips[:, None], pulled, crafted)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Attacks the target rows chunk by chunk inside the deadline.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The verdict (`judge`), truncated with the partial rate when the
            deadline falls between chunks, or unassessable when the attack
            does not apply or no row can be attacked.
        """
        bridge = estimator.Bridge.wrap(inputs)
        if reason := self.unsupported(inputs, bridge):
            return self.refuse(reason)
        if all(bridge.constraints.fixed):
            return self.refuse("no mutable numeric column to perturb")
        rng = numpy.random.default_rng(inputs.seed)
        targets = decisions.Targets.pick(
            inputs, bridge.decision, self.sample, rng
        )
        if not len(targets):
            return self.refuse("no complete, correctly decided row to attack")
        parts: list[decisions.Strikes] = []
        with bridge.seeded(inputs.seed):
            tool = self.prepare(inputs, bridge)
            for start in range(0, len(targets), self.chunk):
                if inputs.expired():
                    return self.stop(inputs, bridge, targets, parts)
                block = slice(start, start + self.chunk)
                crafted = self.craft(tool, bridge, targets.matrix[block])
                if self.refine:
                    crafted = self.shrink(
                        bridge, targets.matrix[block], crafted
                    )
                parts.append(
                    decisions.Strikes.measure(
                        bridge.decision,
                        bridge.constraints,
                        targets.matrix[block],
                        targets.clean[block],
                        crafted,
                    )
                )
            return self.judge(
                inputs, bridge, targets, decisions.Strikes.join(parts)
            )

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Holds the feasible success rate to `success`.

        Args:
            inputs: The evaluation data.
            bridge: The bridge attacked.
            targets: The rows attacked.
            strikes: What the attack did to them.

        Returns:
            Pass or fail on the Clopper-Pearson interval of the rate, with
            the one-sided binomial p-value against `success` in the detail
            under "pvalue", which the family's Holm correction reads.
        """
        del inputs, targets
        hits = strikes.successes(self.epsilon)
        interval = probe.Interval.exact(int(hits.sum()), len(hits))
        detail = {
            **self.detail(bridge, strikes),
            "pvalue": self.exceeding(int(hits.sum()), len(hits), self.success),
        }
        return self.decide(interval, self.bar(), detail)

    @staticmethod
    def exceeding(count: int, trials: int, bar: float) -> float:
        """One-sided exact binomial p-value that a rate exceeds a bar.

        Args:
            count: The successes.
            trials: Out of this many (at least one).
            bar: The rate under the null hypothesis.

        Returns:
            P(X >= count) for X ~ Binomial(trials, bar).
        """
        test = stats.binomtest(count, trials, bar, alternative="greater")
        return float(test.pvalue)

    def bar(self) -> verdict.Ceiling:
        """The named threshold.

        Returns:
            The `success` ceiling.
        """
        return verdict.Ceiling(name="success", value=self.success)

    def detail(
        self, bridge: estimator.Bridge, strikes: decisions.Strikes
    ) -> dict[str, int | float | str | None]:
        """The verdict detail: bridge, decision, budget and counts.

        Args:
            bridge: The bridge attacked.
            strikes: What the attack did.

        Returns:
            The detail mapping (no row values).
        """
        return {
            "bridge": type(bridge).__name__.lower(),
            "decision": bridge.decision.meaning,
            "epsilon": self.epsilon,
            **strikes.summary(self.epsilon),
        }

    def stop(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        parts: list[decisions.Strikes],
    ) -> verdict.Verdict:
        """The truncated verdict, with the rate over the rows attacked.

        Args:
            inputs: The evaluation data (unused here).
            bridge: The bridge attacked.
            targets: The rows planned.
            parts: The strikes of the chunks attacked so far.

        Returns:
            A truncated verdict.
        """
        del inputs
        planned = len(targets)
        done = sum(len(part.flipped) for part in parts)
        if not parts:
            return self.truncate(done=0, planned=planned, threshold=self.bar())
        strikes = decisions.Strikes.join(parts)
        hits = strikes.successes(self.epsilon)
        interval = probe.Interval.exact(int(hits.sum()), len(hits))
        return self.truncate(
            done=done,
            planned=planned,
            statistic=interval.estimate,
            low=interval.low,
            high=interval.high,
            threshold=self.bar(),
            detail=self.detail(bridge, strikes),
        )


class Jump(Attack):
    """D3: HopSkipJump, a hard-label attack on any estimator [77].

    Attributes:
        iterations: HopSkipJump iterations, 20.
        queries: Most model queries per gradient estimate, 500. Derivation:
            section 2.4 budgets 1k queries a row; two estimates at 500 and
            the boundary searches stay near that.
        trials: Queries of the first gradient estimate, 50.
    """

    name = "evasion_hopskipjump"
    ids = ("D3",)
    cost = verdict.Cost.MID
    citations = ("[77]",)
    masked = True
    iterations: ClassVar[int] = 20
    queries: ClassVar[int] = 500
    trials: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds HopSkipJump on the black box, L-infinity, seeded.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge attacked.

        Returns:
            The attack, started from seeded points (`estimator.Hop`).
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        attack = attacks.HopSkipJump(
            bridge.box,
            norm=numpy.inf,
            max_iter=self.iterations,
            max_eval=self.queries,
            init_eval=self.trials,
            init_size=self.trials,
            verbose=False,
        )
        return estimator.Hop(attack, bridge, self.trials)


class Excess(Jump):
    """D3 with D8 and D17: attack success beyond random noise (default).

    The default-suite evasion test (decision L6): HopSkipJump on a capped
    sample, every output through the D8 filter, and on the same rows the
    D17 flip rate of random noise of the same L-infinity norm [84]. The
    statistic is the mean per-row excess (attack success minus random flip
    rate) with a paired bootstrap interval; it fails when the lower bound
    exceeds `excess`.

    Attributes:
        excess: Ceiling on the excess success rate, 0.10. Derivation: the
            corruption-robustness bar `fragile` (section 3.2): a
            worst-case perturbation inside measurement noise that changes
            more than one correct decision in ten beyond what equal-sized
            random noise changes marks an attackable model. A margin is
            needed: any smooth classifier has a positive excess (the attack
            searches, the noise does not), so a bar at zero would fail
            every model with rows near its boundary.
    """

    name = "evasion_excess"
    ids = ("D3", "D8", "D17")
    cost = verdict.Cost.MID
    citations = ("[77]", "[82]", "[84]")
    sample = CAP
    iterations = 10
    queries = 200
    trials = 20
    excess: ClassVar[float] = 0.10

    def bar(self) -> verdict.Ceiling:
        """The named threshold.

        Returns:
            The `excess` ceiling.
        """
        return verdict.Ceiling(name="excess", value=self.excess)

    def gaps(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Per-row attack success and random flip rate on the same rows.

        Args:
            inputs: The evaluation data (its seed drives the noise).
            bridge: The bridge attacked.
            targets: The rows; the first `len(strikes.flipped)` were
                attacked.
            strikes: What the attack did to them.

        Returns:
            The success flags (as floats) and the random flip rates.
        """
        hits = strikes.successes(self.epsilon).astype(float)
        done = slice(0, len(hits))
        rates = noise.Noise().flips(
            bridge.decision,
            bridge.constraints,
            targets.matrix[done],
            targets.clean[done],
            numpy.random.default_rng(inputs.seed),
            self.epsilon,
        )
        return hits, rates

    def stop(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        parts: list[decisions.Strikes],
    ) -> verdict.Verdict:
        """The truncated verdict, with the excess over the rows attacked.

        No bootstrap runs after the deadline, so the partial excess has
        no interval.

        Args:
            inputs: The evaluation data.
            bridge: The bridge attacked.
            targets: The rows planned.
            parts: The strikes of the chunks attacked so far.

        Returns:
            A truncated verdict.
        """
        if not parts:
            return self.truncate(
                done=0, planned=len(targets), threshold=self.bar()
            )
        strikes = decisions.Strikes.join(parts)
        hits, rates = self.gaps(inputs, bridge, targets, strikes)
        return self.truncate(
            done=len(hits),
            planned=len(targets),
            statistic=float((hits - rates).mean()),
            threshold=self.bar(),
            detail={
                **self.detail(bridge, strikes),
                "attack": float(hits.mean()),
                "random": float(rates.mean()),
            },
        )

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Holds the paired excess over random noise to `excess`.

        Args:
            inputs: The evaluation data.
            bridge: The bridge attacked.
            targets: The rows attacked.
            strikes: What the attack did to them.

        Returns:
            Pass, fail, or truncated when the bootstrap was cut.
        """
        hits, rates = self.gaps(inputs, bridge, targets, strikes)
        gaps = hits - rates
        interval = probe.Interval.resample(
            inputs, functools.partial(targets.average, gaps)
        )
        detail = {
            **self.detail(bridge, strikes),
            "attack": float(hits.mean()),
            "random": float(rates.mean()),
        }
        return self.decide(interval, self.bar(), detail)


class Transfer(Excess):
    """D16: PGD on a logistic surrogate, replayed on the victim [74].

    The surrogate learns the victim's decisions on the development rows,
    so the attack needs no access to the victim beyond its labels. Held,
    like `Excess`, against random noise of the same norm.
    """

    name = "evasion_transfer"
    ids = ("D16",)
    cost = verdict.Cost.MID
    citations = ("[74]",)
    sample = 100

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Refuses without development rows to fit the surrogate on.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "".
        """
        if inputs.reference is None:
            return "no development rows to fit the surrogate on"
        labels = self.lessons(inputs, bridge)[1]
        if len(numpy.unique(labels)) < decisions.FEWEST:
            return "the victim decides one class on every development row"
        return super().unsupported(inputs, bridge)

    @staticmethod
    def lessons(
        inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The development rows and the victim's decisions on them.

        Args:
            inputs: The evaluation data, with development rows.
            bridge: The victim's bridge.

        Returns:
            The complete development rows, scaled, and their decisions.
        """
        space = bridge.decision.space
        matrix = space.matrix(inputs.reference[list(space.columns)])
        matrix = matrix[~numpy.isnan(matrix).any(axis=1)]
        return matrix, bridge.decision.labels(matrix)

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Fits the surrogate on the victim's decisions and builds PGD on it.

        Args:
            inputs: The evaluation data, with development rows.
            bridge: The victim's bridge.

        Returns:
            PGD on the surrogate.
        """
        matrix, labels = self.lessons(inputs, bridge)
        surrogate = linear_model.LogisticRegression(max_iter=1000)
        surrogate.fit(matrix, labels)
        scikitlearn = library.Library.load(
            "art.estimators.classification.scikitlearn"
        )
        wrapped = scikitlearn.ScikitlearnLogisticRegression(
            model=surrogate, clip_values=bridge.constraints.clip()
        )
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.ProjectedGradientDescent(
            wrapped,
            norm=numpy.inf,
            eps=self.epsilon,
            eps_step=self.epsilon / 4,
            max_iter=20,
            verbose=False,
        )


class Boundary(Attack):
    """D4: the Boundary attack, a cross-check of HopSkipJump [78].

    Attributes:
        iterations: Boundary attack iterations, 50.
    """

    name = "evasion_boundary"
    ids = ("D4",)
    cost = verdict.Cost.OPTIN
    citations = ("[78]",)
    iterations: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds the untargeted Boundary attack on the black box.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge attacked.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.BoundaryAttack(
            bridge.box,
            targeted=False,
            max_iter=self.iterations,
            num_trial=10,
            sample_size=10,
            init_size=50,
            verbose=False,
        )


class Zoo(Attack):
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


class Budget(Attack):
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


class Branch(Attack):
    """D1: ART's decision-tree attack on a single scikit-learn tree [74].

    Default beside `Excess` (L6), on `CAP` rows; other models: unassessable.
    """

    name = "evasion_tree"
    ids = ("D1",)
    cost = verdict.Cost.MID
    citations = ("[74]",)
    tasks = diagnostics.CLASSIFICATION
    sample = CAP

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Refuses anything but one decision tree on numeric columns.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "".
        """
        if not bridge.branch:
            return "the tree attack needs one scikit-learn decision tree"
        return super().unsupported(inputs, bridge)

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds the tree attack on the raw tree.

        Args:
            inputs: The evaluation data (unused).
            bridge: The tree's bridge.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.DecisionTreeAttack(bridge.model, verbose=False)

    def craft(
        self, tool: Any, bridge: estimator.Bridge, matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """Attacks in the tree's raw units and maps the result back.

        Args:
            tool: The tree attack.
            bridge: The tree's bridge.
            matrix: The chunk's rows, scaled.

        Returns:
            The adversarial rows, scaled.
        """
        return bridge.outer(tool.generate(x=bridge.inner(matrix)))
