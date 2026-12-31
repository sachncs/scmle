"""Robustness certificates and their soundness checks.

Three tests of plan/research/ml_testing.md section 2.4 bound the distance
to the nearest adversarial row from below, and check the bound against an
attack that bounds it from above:

- `Clique` (D2, [75] [76]): ART's clique verification of a tree ensemble
  gives a certified L-infinity bound per row; HopSkipJump gives an upper
  bound. A certified bound above an attack-found distance means the
  verifier or the attack is broken.
- `Clever` (D14, [89] [90]): the CLEVER score, computed on ART's class
  gradients, estimates the minimal perturbation from sampled gradient
  norms; when HopSkipJump finds a
  smaller one on more than `contradict` of the rows, the gradients lie
  (masking) or the estimate is unsound.
- `Smoothing` (D18, [92]): randomized smoothing (Cohen et al.) certifies
  an L2 radius from Monte Carlo votes under Gaussian noise. It is written
  in-house on the decision, so it applies to any estimator (ART's smoothing
  wrappers need a torch or TensorFlow network). Soundness: points inside
  the certified radius must keep the smoothed class except on about
  `alpha` of the certified rows.
"""

import logging
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import constraints
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import evasion
from scmle.evaluation.adversarial import gradient
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The vote share a smoothed class must exceed to be certified (Cohen et al.).
MAJORITY = 0.5


class Clique(evasion.Jump):
    """D2: clique verification of a tree ensemble, against an attack [75] [76].

    ART 1.20 verifies only rows whose features all lie in [0, 1], in raw
    units, and perturbs every feature (immutables included), so its bound
    is conservative. The budget in raw units is `epsilon` times the
    smallest standard deviation of a mutable column. The statistic is the
    share of target rows whose certified bound falls below that budget,
    held to `uncertified`; any row whose certified bound exceeds the
    feasible HopSkipJump distance fails the test outright.

    Attributes:
        uncertified: Ceiling on the share of rows not certified at the
            budget, 0.5, read on its Clopper-Pearson lower bound.
            Derivation: the certified counterpart of the attacks'
            `success` = 0.5 (relative robust accuracy 0.5).
        searches: Binary search steps of the verification, 5.
        clique: Largest clique the verification merges, 2 (ART default).
        level: Clique levels, 2 (ART default).
        sample: The most target rows, 30 (verification runs row by row).
    """

    name = "evasion_clique"
    ids = ("D2",)
    cost = verdict.Cost.OPTIN
    citations = ("[75]", "[76]")
    tasks = diagnostics.CLASSIFICATION
    sample = 30
    chunk = 5
    uncertified: ClassVar[float] = 0.5
    searches: ClassVar[int] = 5
    clique: ClassVar[int] = 2
    level: ClassVar[int] = 2

    def unsupported(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> str:
        """Refuses anything but a tree ensemble on features within [0, 1].

        Args:
            inputs: The evaluation data.
            bridge: The bridge.

        Returns:
            The reason, or "".
        """
        if not bridge.trees:
            return (
                "clique verification needs a tree ensemble (scikit-learn "
                "forest or boosting, XGBoost, LightGBM) on numeric columns"
            )
        space = bridge.decision.space
        low, high = bridge.constraints.clip()
        raw = space.raw(numpy.vstack([low, high]))
        if raw.min() < 0 or raw.max() > 1:
            return "ART 1.20 clique verification needs every feature in [0, 1]"
        return super().unsupported(inputs, bridge)

    def prepare(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Builds HopSkipJump in raw units, the upper bound.

        Args:
            inputs: The evaluation data (unused).
            bridge: The ensemble's bridge.

        Returns:
            The attack on the raw black box.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.HopSkipJump(
            bridge.rawbox(),
            norm=numpy.inf,
            max_iter=self.iterations,
            max_eval=self.queries,
            init_eval=self.trials,
            init_size=self.trials,
            verbose=False,
        )

    def craft(
        self, tool: Any, bridge: estimator.Bridge, matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """Attacks in raw units and maps the result back.

        Args:
            tool: HopSkipJump on the raw black box.
            bridge: The ensemble's bridge.
            matrix: The chunk's rows, scaled.

        Returns:
            The adversarial rows, scaled.
        """
        raw = bridge.inner(matrix)
        mask = numpy.broadcast_to(bridge.constraints.mask(), raw.shape)
        return bridge.outer(tool.generate(x=raw, mask=numpy.array(mask)))

    def budget(self, bridge: estimator.Bridge) -> float:
        """The L-infinity budget in raw units.

        Args:
            bridge: The ensemble's bridge.

        Returns:
            `epsilon` times the smallest mutable standard deviation.
        """
        scale = numpy.asarray(bridge.decision.space.scale)
        return float(self.epsilon * scale[bridge.constraints.mask() > 0].min())

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Certifies each target row and checks the bound invariant.

        Args:
            inputs: The evaluation data, with its deadline.
            bridge: The ensemble's bridge.
            targets: The rows.
            strikes: What HopSkipJump did, the upper bounds.

        Returns:
            Fail on any invariant violation; else the `uncertified`
            verdict; truncated when the deadline cuts the verification.
        """
        metrics = library.Library.load("art.metrics")
        verifier = metrics.RobustnessVerificationTreeModelsCliqueMethod(
            classifier=bridge.model, verbose=False
        )
        budget = self.budget(bridge)
        raw = bridge.inner(targets.matrix)
        found = bridge.inner(strikes.rows)
        upper = numpy.abs(found - raw).max(axis=1)
        bounds: list[float] = []
        threshold = verdict.Ceiling(name="uncertified", value=self.uncertified)
        for row in range(len(targets)):
            if inputs.expired():
                below = numpy.asarray(bounds) < budget
                partial = probe.Interval.exact(int(below.sum()), len(below))
                return self.truncate(
                    done=row,
                    planned=len(targets),
                    statistic=partial.estimate,
                    low=partial.low if bounds else None,
                    high=partial.high if bounds else None,
                    threshold=threshold,
                )
            label = bridge.decision.onehot(targets.clean[row : row + 1])
            bound = verifier.verify(
                raw[row : row + 1],
                label,
                eps_init=budget,
                nb_search_steps=self.searches,
                max_clique=self.clique,
                max_level=self.level,
            )[0]
            bounds.append(float(bound))
        certified = numpy.asarray(bounds)
        broken = strikes.feasible & (certified > upper + constraints.SLACK)
        detail = {
            **self.detail(bridge, strikes),
            "budget": budget,
            "certified": int((certified >= budget).sum()),
            "broken": int(broken.sum()),
        }
        if broken.any():
            return self.issue(
                verdict.Status.FAIL,
                threshold=threshold,
                reason=f"certified bound above an attack-found distance on "
                f"{int(broken.sum())} rows: the verifier or the attack is "
                "broken",
                detail=detail,
            )
        below = certified < budget
        interval = probe.Interval.exact(int(below.sum()), len(below))
        detail["pvalue"] = self.exceeding(
            int(below.sum()), len(below), self.uncertified
        )
        return self.decide(interval, threshold, detail)


class Clever(gradient.Gradient, evasion.Jump):
    """D14: CLEVER scores, contradicted by HopSkipJump distances [89] [90].

    For each target row HopSkipJump flips, the untargeted CLEVER score
    (Weng et al. [89]) estimates the smallest L-infinity perturbation that
    changes the class: the margin to each other class over the Lipschitz
    constant, which is the location of a reverse Weibull fitted to batch
    maxima of L1 gradient norms sampled in a ball of `radius`. ART 1.20's
    `clever_u` passes a numpy integer label that its scikit-learn
    logistic wrapper rejects, so `score` runs the same estimate here on
    ART's class gradients. A row contradicts the score when the feasible
    HopSkipJump distance is below it. The statistic is the contradiction
    share, held to `contradict` on its Clopper-Pearson lower bound.

    Attributes:
        contradict: Ceiling on the contradiction share, 0.05. Derivation:
            section 2.4 D14 tests the contradiction count binomially
            against 0.05, the per-test size `alpha` of section 0.
        radius: Radius of the gradient-sampling ball, 2.0 SD: wide enough
            to reach the boundary of every row the attack flips within
            `epsilon` twenty times over; the score is capped at it.
        batches: Gradient batches per row, 10 (CLEVER's extreme-value fit
            takes one maximum per batch).
        size: Samples per batch, 20.
        pool: Pool of sampled points per row, in batches (ART's default
            `pool_factor`), 10.
        sample: The most target rows, 30 (CLEVER runs row by row).
    """

    name = "evasion_clever"
    ids = ("D14",)
    cost = verdict.Cost.OPTIN
    citations = ("[89]", "[90]")
    sample = 30
    chunk = 5
    contradict: ClassVar[float] = 0.05
    radius: ClassVar[float] = 2.0
    batches: ClassVar[int] = 10
    size: ClassVar[int] = 20
    pool: ClassVar[int] = 10

    def score(
        self,
        bridge: estimator.Bridge,
        row: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> float:
        """The untargeted CLEVER score of one row, L-infinity.

        Args:
            bridge: The bridge, with class gradients.
            row: The row, scaled.
            rng: The source of randomness.

        Returns:
            The smallest margin-over-Lipschitz estimate over the other
            classes, capped at `radius`. Points are sampled, and gradient
            L1 norms (the dual of L-infinity) taken, over the mutable
            columns only: the bound concerns the moves an attack may make,
            and counting immutable gradients would inflate the Lipschitz
            estimate and hide contradictions.
        """
        model = bridge.model
        values = numpy.asarray(model.predict(row[None]))[0]
        top = int(values.argmax())
        count = self.pool * self.size
        low, high = bridge.constraints.clip()
        mask = bridge.constraints.mask()
        spread = rng.uniform(-self.radius, self.radius, (count, row.size))
        points = numpy.clip(row + spread * mask, low, high)
        picks = rng.choice(count, (self.batches, self.size))
        found = self.radius
        for other in range(len(values)):
            if other == top:
                continue
            slope = model.class_gradient(
                points, label=numpy.full(count, top)
            ) - model.class_gradient(points, label=numpy.full(count, other))
            norms = numpy.abs(slope.reshape(count, -1) * mask).sum(axis=1)
            maxima = norms[picks].max(axis=1)
            location = stats.weibull_min.fit(-maxima, 1.0)[1]
            if location is None:
                raise errors.ScmleError("the Weibull fit returned no location")
            lipschitz = -location if location < 0 else float(maxima.max())
            if lipschitz > 0:
                found = min(found, (values[top] - values[other]) / lipschitz)
        return float(found)

    def judge(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
        strikes: decisions.Strikes,
    ) -> verdict.Verdict:
        """Scores each flipped row with CLEVER and counts contradictions.

        Args:
            inputs: The evaluation data, with its deadline.
            bridge: The bridge, with gradients.
            targets: The rows.
            strikes: What HopSkipJump did.

        Returns:
            The `contradict` verdict; truncated when the deadline cuts the
            scoring; unassessable when the attack flipped no row.
        """
        rows = numpy.flatnonzero(strikes.feasible)
        if not rows.size:
            return self.refuse(
                "the attack flipped no row to compare CLEVER with"
            )
        threshold = verdict.Ceiling(name="contradict", value=self.contradict)
        rng = numpy.random.default_rng(inputs.seed)
        found: list[bool] = []
        for done, row in enumerate(rows):
            if inputs.expired():
                partial = probe.Interval.exact(sum(found), len(found))
                return self.truncate(
                    done=done,
                    planned=len(rows),
                    statistic=partial.estimate,
                    threshold=threshold,
                )
            score = self.score(bridge, targets.matrix[row], rng)
            found.append(
                bool(strikes.distance[row] < score - constraints.SLACK)
            )
        interval = probe.Interval.exact(sum(found), len(found))
        detail = {
            **self.detail(bridge, strikes),
            "scored": len(found),
            "pvalue": self.exceeding(sum(found), len(found), self.contradict),
        }
        return self.decide(interval, threshold, detail)


class Smoothing(probe.Probe):
    """D18: randomized-smoothing certificates and their soundness [92].

    For each target row: `select` noisy copies (Gaussian, `sigma` SD on
    mutable columns) pick the smoothed class; `draws` more give the
    one-sided Clopper-Pearson lower bound pA of its vote share; the row is
    certified when pA > 1/2, with L2 radius `sigma` * Phi^-1(pA) (Cohen et
    al.). Soundness: each certified row is moved `inside` of its radius
    toward the base model's nearest boundary (HopSkipJump, L2), and the
    move violates the certificate when the smoothed class there loses its
    majority significantly (one-sided upper bound below 1/2). The
    statistic is the violation share among certified rows, held to
    `soundness`.

    Attributes:
        sigma: Noise standard deviation in SD units, 0.25. Derivation:
            with `draws` = 200 a unanimous vote gives pA = 0.05^(1/200) =
            0.985, so the largest radius is 0.25 * 2.17 = 0.54 SD, the L2
            norm of the default L-infinity box (0.1 SD) in up to 29 mutable
            columns; a larger sigma blurs the base model's accuracy.
        soundness: Ceiling on the violation share, 0.05, read on its
            Clopper-Pearson lower bound. Derivation: each certificate holds
            with probability 1 - `alpha`, so a sound radius is violated on
            at most `alpha` = 0.05 of the certified rows.
        alpha: Size of each certificate and of the violation test, 0.05.
        inside: Fraction of the radius the soundness move covers, 0.9: the
            smoothed class keeps pA >= Phi(0.1 Phi^-1(pA)) > 1/2 there.
        select: Noisy copies that pick the class, 50.
        draws: Noisy copies that bound its share, 200.
        sample: The most target rows, 40.
        chunk: Rows per unit of work between deadline checks, 10.
    """

    name = "evasion_smoothing"
    ids = ("D18",)
    axis = verdict.Axis.EVASION
    cost = verdict.Cost.OPTIN
    citations = ("[92]",)
    tasks = decisions.DECIDED
    family = "evasion"
    passes = 50.0
    units = 4
    sigma: ClassVar[float] = 0.25
    soundness: ClassVar[float] = 0.05
    alpha: ClassVar[float] = 0.05
    inside: ClassVar[float] = 0.9
    select: ClassVar[int] = 50
    draws: ClassVar[int] = 200
    sample: ClassVar[int] = 40
    chunk: ClassVar[int] = 10

    def radius(self, share: numpy.ndarray) -> numpy.ndarray:
        """The certified L2 radius of a lower-bounded vote share.

        Args:
            share: One-sided lower bounds of the top class's share.

        Returns:
            `sigma` * Phi^-1(share); not positive when share <= 1/2.
        """
        return self.sigma * stats.norm.ppf(share)

    def votes(
        self,
        decision: decisions.Decision,
        rules: constraints.Constraints,
        matrix: numpy.ndarray,
        count: int,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """The class votes of noisy copies of each row.

        Args:
            decision: The base decision.
            rules: The constraints (noise moves mutable columns only).
            matrix: The rows, scaled.
            count: Noisy copies per row.
            rng: The source of randomness.

        Returns:
            Per row, the number of copies decided as each class.
        """
        stacked = numpy.repeat(matrix, count, axis=0)
        jitter = rng.standard_normal(stacked.shape) * rules.mask()
        labels = decision.labels(stacked + self.sigma * jitter)
        labels = labels.reshape(len(matrix), count)
        return numpy.stack(
            [(labels == k).sum(axis=1) for k in range(decision.classes)], axis=1
        )

    def certify(
        self,
        bridge: estimator.Bridge,
        matrix: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Certifies a chunk of rows and probes each certificate.

        Args:
            bridge: The bridge (decision, constraints, black box).
            matrix: The rows, scaled.
            rng: The source of randomness.

        Returns:
            Per row: the certified radius (0 when abstaining), whether it
            is certified, and whether the soundness move violated it.
        """
        decision, rules = bridge.decision, bridge.constraints
        rows = numpy.arange(len(matrix))
        top = self.votes(decision, rules, matrix, self.select, rng).argmax(1)
        hits = self.votes(decision, rules, matrix, self.draws, rng)[rows, top]
        share = stats.beta.ppf(self.alpha, hits, self.draws - hits + 1)
        share = numpy.nan_to_num(share, nan=0.0)
        certified = share > MAJORITY
        radius = numpy.where(certified, self.radius(share), 0.0)
        attacks = library.Library.load("art.attacks.evasion")
        tool = attacks.HopSkipJump(
            bridge.box,
            norm=2,
            max_iter=10,
            max_eval=200,
            init_eval=20,
            init_size=20,
            verbose=False,
        )
        mask = numpy.array(numpy.broadcast_to(rules.mask(), matrix.shape))
        moved = tool.generate(x=matrix, mask=mask) - matrix
        length = numpy.linalg.norm(moved, axis=1)
        random = rng.standard_normal(matrix.shape) * rules.mask()
        moved = numpy.where(length[:, None] > 0, moved, random)
        unit = moved / numpy.linalg.norm(moved, axis=1, keepdims=True)
        point = matrix + (self.inside * radius)[:, None] * unit
        kept = self.votes(decision, rules, point, self.draws, rng)[rows, top]
        upper = stats.beta.ppf(1 - self.alpha, kept + 1, self.draws - kept)
        upper = numpy.nan_to_num(upper, nan=1.0)
        return radius, certified, certified & (upper < MAJORITY)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Certifies the target rows and holds violations to `soundness`.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The `soundness` verdict; truncated with the partial share when
            the deadline falls between chunks; unassessable when nothing
            can be certified.
        """
        bridge = estimator.Bridge.wrap(inputs)
        if reason := bridge.decision.problem():
            return self.refuse(reason)
        if all(bridge.constraints.fixed):
            return self.refuse("no mutable numeric column to perturb")
        rng = numpy.random.default_rng(inputs.seed)
        targets = decisions.Targets.pick(
            inputs, bridge.decision, self.sample, rng
        )
        if not len(targets):
            return self.refuse("no complete, correctly decided row to certify")
        threshold = verdict.Ceiling(name="soundness", value=self.soundness)
        parts: list[tuple[numpy.ndarray, ...]] = []
        with bridge.seeded(inputs.seed):
            for start in range(0, len(targets), self.chunk):
                if inputs.expired():
                    return self.halt(parts, start, len(targets), threshold)
                block = targets.matrix[start : start + self.chunk]
                parts.append(self.certify(bridge, block, rng))
        radius, certified, broken = (
            numpy.concatenate([part[k] for part in parts]) for k in range(3)
        )
        detail = {
            "decision": bridge.decision.meaning,
            "sigma": self.sigma,
            "rows": len(targets),
            "certified": int(certified.sum()),
            "median": (
                float(numpy.median(radius[certified]))
                if certified.any()
                else None
            ),
        }
        if not certified.any():
            return self.refuse("no row could be certified", detail)
        interval = probe.Interval.exact(int(broken.sum()), int(certified.sum()))
        detail["pvalue"] = evasion.Attack.exceeding(
            int(broken.sum()), int(certified.sum()), self.soundness
        )
        return self.decide(interval, threshold, detail)

    def halt(
        self,
        parts: list[tuple[numpy.ndarray, ...]],
        done: int,
        planned: int,
        threshold: verdict.Threshold,
    ) -> verdict.Verdict:
        """The truncated verdict, with the share over the rows certified.

        Args:
            parts: Per chunk, the radii, certified flags and violations.
            done: Rows processed.
            planned: Rows planned.
            threshold: The `soundness` ceiling.

        Returns:
            A truncated verdict.
        """
        certified = sum(int(part[1].sum()) for part in parts)
        broken = sum(int(part[2].sum()) for part in parts)
        interval = probe.Interval.exact(broken, certified)
        return self.truncate(
            done=done,
            planned=planned,
            statistic=interval.estimate,
            low=interval.low if certified else None,
            high=interval.high if certified else None,
            threshold=threshold,
            detail={"certified": certified},
        )
