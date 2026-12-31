"""G11: model inversion, a class representative rebuilt from the model.

When each class stands for an individual (a face, a customer, a device),
the input that maximises the model's confidence in a class can rebuild
that individual's training rows (Fredrikson et al. [22]). `Inversion`
maximises each class's probability, then asks whether the result lies
nearer the class's training rows than its held-out rows: a class
representative near the class centre is as close to both, while a rebuilt
training row is closer to the training rows (plan/research/ml_testing.md
section 2.7, G11). Opt-in by cost (section 3.3,
`assurance.extended.privacy`).

The search runs in the scaled space of `adversarial.estimator.Bridge`.
A model with class gradients there (a logistic regression on numbers) is
inverted by ART's `MIFace`, loaded through `holistic.library.Library`;
any other model has no gradient ART can read, so its probabilities are
maximised by a seeded black-box hill climb.
"""

import logging
from typing import ClassVar

import numpy
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Inversion(probe.Probe):
    """G11: rebuilt class representatives against train and held-out rows.

    For each class with training and held-out rows (at most `classes`,
    seeded), the representative's distance to the nearest training row of
    its class is compared with its distance to the nearest held-out row of
    the class, both sets cut to the same size. A one-sided Wilcoxon
    signed-rank test across classes asks whether the training rows are
    nearer; it fails when the p-value is below `alpha`.

    Attributes:
        alpha: Size of the test, 0.05 (section 0, `alpha`).
        classes: Most classes inverted, 50. Derivation: at 50 classes the
            one-sided signed-rank test (efficiency 0.955 of the t-test)
            finds a mean shift of (1.645 + 0.842) / sqrt(0.955 x 50) =
            0.36 standard deviations of the differences with power 0.8.
        fewest: Fewest classes the test needs, 5. Derivation: the exact
            one-sided signed-rank test of n pairs reaches at best
            p = 2^-n, which is first below `alpha` at n = 5 (0.031).
        steps: Hill-climb rounds of the black-box search, 100.
        batch: Candidates per round, 20 (2000 queries per class, the
            1k-to-10k query budget of a mid-cost attack, section 2.4).
        spread: First proposal spread, 0.5 standard deviations; it halves
            after a round without gain, so 100 rounds can resolve the
            peak far below the 0.1 SD attack budget of section 2.4.
        iterations: MIFace gradient steps, 200.
    """

    name = "model_inversion"
    ids = ("G11",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.OPTIN
    citations = ("[22]",)
    tasks = diagnostics.CLASSIFICATION
    passes = 4.0
    alpha: ClassVar[float] = 0.05
    classes: ClassVar[int] = 50
    fewest: ClassVar[int] = 5
    steps: ClassVar[int] = 100
    batch: ClassVar[int] = 20
    spread: ClassVar[float] = 0.5
    iterations: ClassVar[int] = 200

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Inverts each class and tests whether training rows are nearer.

        Args:
            inputs: The fitted classifier, its development rows and labels,
                and the evaluation rows.

        Returns:
            The verdict; unassessable without development rows or
            probabilities, or with fewer than `fewest` usable classes.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        if not hasattr(inputs.estimator, "predict_proba"):
            return self.refuse("the classifier gives no class probabilities")
        bridge = estimator.Bridge.wrap(inputs)
        space = bridge.decision.space
        known = list(getattr(inputs.estimator, "classes_", []))
        train = space.matrix(inputs.reference[list(space.columns)])
        held = space.matrix(inputs.features[list(space.columns)])
        sides = (
            (train, numpy.asarray(inputs.labels)),
            (held, numpy.asarray(inputs.target)),
        )
        usable = [
            index
            for index, label in enumerate(known)
            if all((side[1] == label).any() for side in sides)
        ]
        rng = numpy.random.default_rng(inputs.seed)
        if len(usable) > self.classes:
            usable = sorted(rng.choice(usable, self.classes, replace=False))
        if len(usable) < self.fewest:
            return self.refuse(
                f"{len(usable)} classes with training and held-out rows, "
                f"fewer than {self.fewest}"
            )
        with bridge.seeded(inputs.seed):
            found = self.invert(
                inputs, bridge, train, numpy.asarray(usable), rng
            )
        if len(found) < len(usable):
            return self.truncate(done=len(found), planned=len(usable))
        gaps = []
        for row, index in zip(found, usable, strict=True):
            near = [matrix[target == known[index]] for matrix, target in sides]
            size = min(len(near[0]), len(near[1]))
            near = [rows[rng.permutation(len(rows))[:size]] for rows in near]
            gaps.append(self.nearest(row, near[0]) - self.nearest(row, near[1]))
        pvalue = float(stats.wilcoxon(gaps, alternative="less").pvalue)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        detail = {
            "classes": len(gaps),
            "nearer": int((numpy.asarray(gaps) < 0).sum()),
            "median": float(numpy.median(gaps)),
            "method": "miface" if bridge.gradient else "hillclimb",
        }
        interval = probe.Interval(estimate=pvalue, low=pvalue, high=pvalue)
        return self.decide(
            interval, verdict.Floor(name="alpha", value=self.alpha), detail
        )

    def invert(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        train: numpy.ndarray,
        usable: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """One representative per class, by MIFace or the hill climb.

        Args:
            inputs: The evaluation data (its deadline).
            bridge: The model's bridge.
            train: The development rows, scaled.
            usable: Class positions to invert.
            rng: The seeded generator of the hill climb.

        Returns:
            One scaled row per class inverted; fewer rows than classes
            when the deadline stopped the hill climb between classes.
        """
        start = numpy.nanmedian(train, axis=0)
        starts = numpy.tile(numpy.nan_to_num(start), (len(usable), 1))
        if bridge.gradient:
            inference = library.Library.load(
                "art.attacks.inference.model_inversion"
            )
            attack = inference.MIFace(
                bridge.model,
                max_iter=self.iterations,
                window_length=self.iterations,
                threshold=1.0,
                learning_rate=0.1,
            )
            return numpy.asarray(attack.infer(starts, y=usable), float)
        found = []
        for place, index in enumerate(usable):
            if inputs.expired():
                break
            found.append(self.climb(bridge, starts[place], int(index), rng))
        return numpy.asarray(found).reshape(len(found), starts.shape[1])

    def climb(
        self,
        bridge: estimator.Bridge,
        start: numpy.ndarray,
        index: int,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Maximises one class's probability by a seeded hill climb.

        Args:
            bridge: The model's bridge (its scores and clip box).
            start: The first point, scaled.
            index: The class position.
            rng: The seeded generator.

        Returns:
            The best point found, inside the clip box, immutable columns
            kept at the start.
        """
        low, high = bridge.constraints.clip()
        mask = bridge.constraints.mask()
        best = start.copy()
        value = float(bridge.decision.scores(best[None])[0, index])
        spread = self.spread
        rounds = 0
        while rounds < self.steps:
            rounds += 1
            noise = rng.normal(0.0, spread, (self.batch, len(best))) * mask
            proposals = numpy.clip(best + noise, low, high)
            scores = bridge.decision.scores(proposals)[:, index]
            top = int(numpy.argmax(scores))
            if scores[top] > value:
                best, value = proposals[top], float(scores[top])
            else:
                spread /= 2.0
        return best

    @staticmethod
    def nearest(row: numpy.ndarray, rows: numpy.ndarray) -> float:
        """Euclidean distance from a row to the nearest of some rows.

        Args:
            row: The representative, scaled.
            rows: Candidate rows, scaled (missing values count as 0).

        Returns:
            The smallest distance.
        """
        gaps = numpy.nan_to_num(rows) - row[None]
        return float(numpy.sqrt((gaps**2).sum(axis=1)).min())
