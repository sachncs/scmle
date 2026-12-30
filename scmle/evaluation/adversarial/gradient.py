"""Gradient evasion attacks, for models whose gradients ART can read.

No bridge wraps a neural network yet, so the only differentiable model
ART reads here is a scikit-learn logistic regression on numeric columns
(`estimator.Linear`); every other estimator gets a named refusal. The
attacks follow plan/research/ml_testing.md section 2.4: LowProFool (D7,
[6] [8]), FGSM (D9, [84]), PGD with its FGSM invariant (D10, [85]),
Carlini-Wagner (D11, [86]), DeepFool with ART's empirical robustness and
loss sensitivity (D13, [88]) and the gradient-masking battery (D15,
[91]). AutoAttack (D12, [87]) runs APGD with a framework loss, needs a
neural estimator, and refuses. Each is an `evasion.Attack`: feasible
successes within `epsilon` only.
"""

import logging
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import evasion
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The refusal of a gradient attack on a model without gradients.
GRADIENTLESS = (
    "the estimator has no gradient in ART: gradient attacks need a "
    "scikit-learn logistic regression on numeric columns; no bridge wraps "
    "a torch or TensorFlow network yet"
)


class Gradient(evasion.Attack):
    """An attack that needs loss or class gradients (intermediate base).

    Attributes:
        alpha: Size of the paired invariant tests, 0.05 (section 0).
    """

    tasks = diagnostics.CLASSIFICATION
    alpha: ClassVar[float] = 0.05

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Refuses a bridge without gradients.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "".
        """
        if not bridge.gradient:
            return GRADIENTLESS
        return super().unsupported(inputs, bridge)

    @staticmethod
    def exceeds(first: numpy.ndarray, second: numpy.ndarray) -> float:
        """One-sided exact McNemar p-value that `first` succeeds more often.

        Args:
            first: Per-row successes of one attack.
            second: Per-row successes of another, on the same rows.

        Returns:
            The p-value of the discordant rows (1.0 when there are none).
        """
        only = int((first & ~second).sum())
        other = int((second & ~first).sum())
        if not only + other:
            return 1.0
        test = stats.binomtest(only, only + other, 0.5, alternative="greater")
        return float(test.pvalue)

    def pgd(
        self,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        budget: float,
        steps: int,
    ) -> decisions.Strikes:
        """Runs PGD on the target rows at a budget.

        Args:
            bridge: The bridge, with gradients.
            targets: The rows.
            budget: The L-infinity budget, scaled.
            steps: PGD iterations.

        Returns:
            The strikes.
        """
        attacks = library.Library.load("art.attacks.evasion")
        tool = attacks.ProjectedGradientDescent(
            bridge.model,
            norm=numpy.inf,
            eps=budget,
            eps_step=budget / 4,
            max_iter=steps,
            verbose=False,
        )
        mask = numpy.broadcast_to(
            bridge.constraints.mask(), targets.matrix.shape
        )
        crafted = tool.generate(x=targets.matrix, mask=numpy.array(mask))
        return decisions.Strikes.measure(
            bridge.decision,
            bridge.constraints,
            targets.matrix,
            targets.clean,
            crafted,
        )


class Imperceptible(Gradient):
    """D7: LowProFool, an importance-weighted imperceptible attack [6] [8].

    Feature importance is the absolute Pearson correlation of each column
    with the model's decisions on the development rows; He et al. [8]
    caution that weighted norms do not make tabular perturbations
    imperceptible to a domain expert, so the verdict counts successes
    within `epsilon` like any other attack.

    Attributes:
        steps: LowProFool steps, 50.
    """

    name = "evasion_lowprofool"
    ids = ("D7",)
    cost = verdict.Cost.OPTIN
    citations = ("[6]", "[8]")
    refine = True
    steps: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds LowProFool with importances from the development rows.

        Args:
            inputs: The evaluation data and development rows.
            bridge: The bridge, with gradients.

        Returns:
            The fitted attack.
        """
        space = bridge.decision.space
        source = (
            inputs.reference
            if inputs.reference is not None
            else inputs.features
        )
        matrix = space.matrix(source[list(space.columns)])
        matrix = matrix[~numpy.isnan(matrix).any(axis=1)]
        labels = bridge.decision.labels(matrix).astype(float)
        weights = numpy.zeros(space.width)
        for place in range(space.width):
            column = matrix[:, place]
            if column.std() > 0 and labels.std() > 0:
                weights[place] = abs(numpy.corrcoef(column, labels)[0, 1])
        attacks = library.Library.load("art.attacks.evasion")
        tool = attacks.LowProFool(
            bridge.model, n_steps=self.steps, norm=numpy.inf, verbose=False
        )
        tool.fit_importances(importance_array=weights + 1e-6)
        return tool

    def craft(
        self, tool: Any, bridge: estimator.Bridge, matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """Pushes each row towards its runner-up class.

        Args:
            tool: The fitted LowProFool.
            bridge: The bridge.
            matrix: The chunk's rows, scaled.

        Returns:
            The adversarial rows, scaled.
        """
        scores = numpy.asarray(bridge.model.predict(matrix))
        runner = numpy.argsort(-scores, axis=1)[:, 1]
        return tool.generate(x=matrix, y=bridge.decision.onehot(runner))


class Fgsm(Gradient):
    """D9: the fast gradient sign method, at its minimal budget [84]."""

    name = "evasion_fgsm"
    ids = ("D9",)
    cost = verdict.Cost.MID
    citations = ("[84]",)
    masked = True

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds FGSM searching budgets up to `epsilon` in tenths.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.FastGradientMethod(
            bridge.model,
            norm=numpy.inf,
            eps=self.epsilon,
            eps_step=self.epsilon / 10,
            minimal=True,
        )


class Pgd(Gradient):
    """D10: projected gradient descent, checked against FGSM [85].

    Invariant: PGD is at least as strong as FGSM on the same rows. When
    FGSM succeeds on significantly more rows (one-sided exact McNemar
    below `alpha`) the attack is broken and the verdict fails with that
    reason. Madry adversarial training needs a neural estimator and is not
    run.

    Attributes:
        steps: PGD iterations, 20.
    """

    name = "evasion_pgd"
    ids = ("D10",)
    cost = verdict.Cost.OPTIN
    citations = ("[85]",)
    masked = True
    steps: ClassVar[int] = 20

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds PGD at `epsilon` with one random restart.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.ProjectedGradientDescent(
            bridge.model,
            norm=numpy.inf,
            eps=self.epsilon,
            eps_step=self.epsilon / 4,
            max_iter=self.steps,
            num_random_init=1,
            verbose=False,
        )

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Checks the FGSM invariant, then holds PGD's rate to `success`.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.
            targets: The rows attacked.
            strikes: What PGD did.

        Returns:
            Fail when the invariant breaks, else the `success` verdict.
        """
        attacks = library.Library.load("art.attacks.evasion")
        tool = attacks.FastGradientMethod(
            bridge.model, norm=numpy.inf, eps=self.epsilon
        )
        mask = numpy.broadcast_to(
            bridge.constraints.mask(), targets.matrix.shape
        )
        crafted = tool.generate(x=targets.matrix, mask=numpy.array(mask))
        fgsm = decisions.Strikes.measure(
            bridge.decision,
            bridge.constraints,
            targets.matrix,
            targets.clean,
            crafted,
        ).successes(self.epsilon)
        pgd = strikes.successes(self.epsilon)
        chance = self.exceeds(fgsm, pgd)
        if chance < self.alpha:
            return self.issue(
                verdict.Status.FAIL,
                statistic=float(pgd.mean()),
                threshold=self.bar(),
                reason="PGD succeeds on fewer rows than FGSM (D10 "
                "invariant): the attack is broken",
                detail={**self.detail(bridge, strikes), "invariant": chance},
            )
        found = super().judge(inputs, bridge, targets, strikes)
        detail = {**found.detail, "fgsm": int(fgsm.sum()), "invariant": chance}
        return self.issue(
            found.status,
            statistic=found.statistic,
            low=found.low,
            high=found.high,
            threshold=found.threshold,
            reason=found.reason,
            detail=detail,
        )


class Carlini(Gradient):
    """D11: the Carlini-Wagner L2 attack; minimal distances [86].

    Attributes:
        iterations: Optimiser iterations per search step, 10.
        searches: Binary search steps over the trade-off constant, 5.
    """

    name = "evasion_carlini"
    ids = ("D11",)
    cost = verdict.Cost.OPTIN
    citations = ("[86]",)
    refine = True
    iterations: ClassVar[int] = 10
    searches: ClassVar[int] = 5

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds the untargeted Carlini-Wagner L2 attack.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.CarliniL2Method(
            bridge.model,
            max_iter=self.iterations,
            binary_search_steps=self.searches,
            learning_rate=0.1,
            initial_const=1.0,
            verbose=False,
        )


class Fool(Gradient):
    """D13: DeepFool minimal perturbations, empirical robustness [88].

    The verdict is the DeepFool success rate within `epsilon`; ART's
    `empirical_robustness` (the mean minimal FGSM perturbation relative to
    the row's norm) and `loss_sensitivity` are reported beside it.

    Attributes:
        iterations: DeepFool iterations, 50.
    """

    name = "evasion_deepfool"
    ids = ("D13",)
    cost = verdict.Cost.MID
    citations = ("[88]",)
    refine = True
    iterations: ClassVar[int] = 50

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds DeepFool.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.

        Returns:
            The attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.DeepFool(
            bridge.model,
            max_iter=self.iterations,
            nb_grads=bridge.decision.classes,
            verbose=False,
        )

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Adds ART's robustness metrics to the `success` verdict.

        Args:
            inputs: The evaluation data.
            bridge: The bridge.
            targets: The rows attacked.
            strikes: What DeepFool did.

        Returns:
            The `success` verdict with `robustness` and `sensitivity`.
        """
        found = super().judge(inputs, bridge, targets, strikes)
        metrics = library.Library.load("art.metrics")
        robustness = metrics.empirical_robustness(
            bridge.model,
            targets.matrix,
            "fgsm",
            {"eps_step": self.epsilon / 10, "eps": 10.0, "minimal": True},
        )
        sensitivity = metrics.loss_sensitivity(
            bridge.model, targets.matrix, bridge.decision.onehot(targets.clean)
        )
        detail = {
            **found.detail,
            "robustness": float(robustness),
            "sensitivity": float(sensitivity),
        }
        return self.issue(
            found.status,
            statistic=found.statistic,
            low=found.low,
            high=found.high,
            threshold=found.threshold,
            reason=found.reason,
            detail=detail,
        )


class Masking(Gradient, evasion.Jump):
    """D15: the gradient-masking battery [91].

    Two flags, each a one-sided exact McNemar test on the same rows,
    corrected together with Holm at `alpha` (section 0: a family of related
    tests): the black-box HopSkipJump succeeds within `epsilon` where white-
    box PGD does not (black box beating white box), and HopSkipJump finds
    a feasible flip at any distance where PGD with an unbounded budget
    finds none. A model with honest gradients raises neither; a model
    whose gradients vanish (saturated scores, as defensive distillation
    produces) raises both. The statistic is the number of flags, held
    exactly to `flags`.

    Attributes:
        flags: Ceiling on the flags raised, 0 (an exact check, section 0).
        unbounded: The unbounded PGD budget, 100 SD: beyond any observed
            range, so the clip to the feasible range is the only limit.
        steps: PGD iterations, 40.
    """

    name = "evasion_masking"
    ids = ("D15",)
    cost = verdict.Cost.OPTIN
    citations = ("[91]",)
    flags: ClassVar[int] = 0
    unbounded: ClassVar[float] = 100.0
    steps: ClassVar[int] = 40

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Raises the masking flags and holds their count to `flags`.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.
            targets: The rows attacked.
            strikes: What HopSkipJump did.

        Returns:
            Fail when any flag is raised.
        """
        del inputs
        black = strikes.successes(self.epsilon)
        white = self.pgd(bridge, targets, self.epsilon, self.steps)
        wide = self.pgd(bridge, targets, self.unbounded, self.steps)
        first = self.exceeds(black, white.successes(self.epsilon))
        second = self.exceeds(strikes.feasible, wide.feasible)
        count = float(self.holm((first, second)))
        detail = {
            **self.detail(bridge, strikes),
            "white": int(white.successes(self.epsilon).sum()),
            "unbounded": int(wide.feasible.sum()),
            "reached": int(strikes.feasible.sum()),
            "boxed": first,
            "open": second,
        }
        return self.decide(
            probe.Interval(estimate=count, low=count, high=count),
            verdict.Ceiling(name="flags", value=float(self.flags)),
            detail,
        )

    def holm(self, pvalues: tuple[float, ...]) -> int:
        """How many flags Holm's step-down procedure raises at `alpha`.

        Args:
            pvalues: The flags' p-values.

        Returns:
            The number rejected: the k-th smallest p-value is compared
            with `alpha` / (m - k + 1) until one is not below it.
        """
        count = 0
        for place, value in enumerate(sorted(pvalues)):
            if value >= self.alpha / (len(pvalues) - place):
                break
            count += 1
        return count


class Auto(probe.Probe):
    """D12: AutoAttack, the worst-case robust accuracy ensemble [87].

    ART's AutoAttack runs APGD with a cross-entropy loss computed by the
    network's framework, so it needs a torch or TensorFlow classifier
    wrapped for ART. No bridge wraps one yet (scmle's Keras models run on
    PyTorch in a worker process), so the test reports unassessable with
    that reason rather than leaving its cell empty.
    """

    name = "evasion_autoattack"
    ids = ("D12",)
    axis = verdict.Axis.EVASION
    cost = verdict.Cost.OPTIN
    citations = ("[87]",)
    tasks = diagnostics.CLASSIFICATION
    family = "evasion"

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refuses: no bridge wraps a neural estimator yet.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Unassessable, naming what is missing.
        """
        kind = type(inputs.estimator).__name__
        return self.refuse(
            "AutoAttack needs a torch or TensorFlow neural classifier "
            "wrapped for ART (APGD's framework loss); no bridge wraps one",
            {"estimator": kind},
        )
