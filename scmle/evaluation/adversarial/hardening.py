"""D19: does a hardening make the model harder to attack, at no clean cost?

`Hardening` refits the candidate on its development rows plus noisy
copies made by ART's Gaussian data augmentation (`GaussianAugmentation`,
Zantedeschi et al. [93]), then attacks the baseline and the hardened model
with the same HopSkipJump (`evasion.Jump`) on the same evaluation rows,
the rows both decide correctly. The hardening is effective when the
feasible attack success falls (a paired bootstrap interval of the drop
whose lower bound clears zero) and clean accuracy is non-inferior within
`margin` (plan/research/ml_testing.md section 2.4, D19 [93] [76]).
Opt-in by cost (section 3.3, `assurance.extended.evasion`): one refit and
two attacks.
"""

import dataclasses
import functools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import base

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import evasion
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Hardening(evasion.Jump):
    """D19: baseline against hardened model on identical attacked rows.

    `harden` builds the hardened model; a subclass may build another
    (adversarial training, a robust tree). The statistic is the mean
    per-row drop in feasible attack success (baseline minus hardened) on
    the rows both models decide correctly, bootstrapped over the
    evaluation rows; it fails unless its lower bound clears zero (a
    `verdict.Lead`: no gain is a rejected hardening claim), then fails
    when the hardened model's clean accuracy is inferior by `margin`.

    Attributes:
        noise: Standard deviation of the augmentation noise in the scaled
            space, 0.1 standard deviations. Derivation: the attack budget
            `epsilon`: the hardened model is trained to keep its decision
            on copies moved about as far as the attack may move a row.
        margin: Non-inferiority margin on clean accuracy, 0.02.
            Derivation: the 95% half-width of an accuracy near 0.8 on
            1500 rows, 1.96 x sqrt(0.16 / 1500) = 0.02; a smaller loss
            cannot be told from resampling noise at the default sizes.
        sample: The most target rows, `evasion.CAP` (50), as the default
            evasion test attacks, since each is attacked twice.
    """

    name = "evasion_hardening"
    ids = ("D19",)
    cost = verdict.Cost.OPTIN
    citations = ("[93]", "[76]")
    tasks = diagnostics.CLASSIFICATION
    passes = 4.0
    sample = evasion.CAP
    noise: ClassVar[float] = 0.1
    margin: ClassVar[float] = 0.02

    def harden(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Refits the candidate on rows plus Gaussian-augmented copies.

        Each complete development row gets one noisy copy (ART's
        `GaussianAugmentation`, standard deviation `noise` in the scaled
        space, inside the clip box), immutable columns left as they were,
        with the row's own label.

        Args:
            inputs: The fitted candidate and its development rows.
            bridge: The baseline's bridge (its space and constraints).

        Returns:
            The hardened model.
        """
        if inputs.reference is None:
            raise errors.ScmleError("hardening needs development rows")
        space, rules = bridge.decision.space, bridge.constraints
        matrix = space.matrix(inputs.reference[list(space.columns)])
        complete = ~numpy.isnan(matrix).any(axis=1)
        preprocessor = library.Library.load("art.defences.preprocessor")
        augmenter = preprocessor.GaussianAugmentation(
            sigma=self.noise, augmentation=False, clip_values=rules.clip()
        )
        noisy = augmenter(matrix[complete])[0].astype(float)
        noisy = matrix[complete] + (noisy - matrix[complete]) * rules.mask()
        frame = inputs.reference[list(space.columns)]
        rows = pandas.concat([frame, space.frame(noisy)], ignore_index=True)
        labels = numpy.concatenate(
            [
                numpy.asarray(inputs.labels),
                numpy.asarray(inputs.labels)[complete],
            ]
        )
        model = cast("Any", base.clone(inputs.estimator))
        return model.fit(rows, labels)

    def obstacle(self, inputs: diagnostics.Input) -> str:
        """Why the hardened twin cannot be built, if it cannot.

        Args:
            inputs: The evaluation data.

        Returns:
            The reason, or "".
        """
        if inputs.reference is None or inputs.labels is None:
            return "no development rows and labels to refit the hardened model"
        if not hasattr(inputs.estimator, "get_params"):
            return "the model cannot be cloned and refitted"
        return ""

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Hardens, attacks both models on the same rows, compares.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The verdict; unassessable when the twin cannot be built or no
            row is decided correctly by both, truncated at the deadline.
        """
        if reason := self.obstacle(inputs):
            return self.refuse(reason)
        baseline = estimator.Bridge.wrap(inputs)
        if reason := self.unsupported(inputs, baseline):
            return self.refuse(reason)
        if all(baseline.constraints.fixed):
            return self.refuse("no mutable numeric column to perturb")
        with baseline.seeded(inputs.seed):
            hardened = dataclasses.replace(
                inputs, estimator=self.harden(inputs, baseline)
            )
        twin = estimator.Bridge.wrap(hardened)
        rng = numpy.random.default_rng(inputs.seed)
        picked = decisions.Targets.pick(
            inputs, baseline.decision, len(inputs.target), rng
        )
        agreed = twin.decision.labels(picked.matrix) == picked.clean
        targets = self.common(picked, agreed, rng)
        if not len(targets):
            return self.refuse("no row both models decide correctly")
        hits = []
        for index, bridge in enumerate((baseline, twin)):
            found = self.strike(inputs, bridge, targets)
            if found is None:
                return self.truncate(
                    done=index, planned=2, threshold=self.lead()
                )
            hits.append(found.successes(self.epsilon).astype(float))
        return self.compare(inputs, hardened, targets, hits)

    def common(
        self,
        picked: decisions.Targets,
        agreed: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> decisions.Targets:
        """The rows both models decide correctly, at most `sample`.

        Args:
            picked: Every eligible row of the baseline.
            agreed: Whether the hardened model decides each the same.
            rng: The seeded sampler.

        Returns:
            The shared targets.
        """
        kept = numpy.flatnonzero(agreed)
        if len(kept) > self.sample:
            kept = numpy.sort(rng.choice(kept, self.sample, replace=False))
        lookup = numpy.full(len(picked.lookup), -1)
        lookup[picked.positions[kept]] = numpy.arange(len(kept))
        return decisions.Targets(
            positions=picked.positions[kept],
            matrix=picked.matrix[kept],
            clean=picked.clean[kept],
            lookup=lookup,
        )

    def strike(
        self,
        inputs: diagnostics.Input,
        bridge: estimator.Bridge,
        targets: decisions.Targets,
    ) -> decisions.Strikes | None:
        """Attacks the targets on one model, chunk by chunk.

        Args:
            inputs: The evaluation data (seed, deadline).
            bridge: The model's bridge.
            targets: The shared rows.

        Returns:
            The strikes, None when the deadline passed.
        """
        parts = []
        with bridge.seeded(inputs.seed):
            tool = self.prepare(inputs, bridge)
            for start in range(0, len(targets), self.chunk):
                if inputs.expired():
                    return None
                block = slice(start, start + self.chunk)
                crafted = self.craft(tool, bridge, targets.matrix[block])
                parts.append(
                    decisions.Strikes.measure(
                        bridge.decision,
                        bridge.constraints,
                        targets.matrix[block],
                        targets.clean[block],
                        crafted,
                    )
                )
        return decisions.Strikes.join(parts)

    def compare(
        self,
        inputs: diagnostics.Input,
        hardened: diagnostics.Input,
        targets: decisions.Targets,
        hits: list[numpy.ndarray],
    ) -> verdict.Verdict:
        """Holds the success drop, then clean accuracy, to their bars.

        Args:
            inputs: The baseline's evaluation data.
            hardened: The same data with the hardened model.
            targets: The shared rows.
            hits: Feasible successes on the baseline, then the hardened.

        Returns:
            The verdict.
        """
        drops = hits[0] - hits[1]
        gain = probe.Interval.resample(
            inputs, functools.partial(targets.average, drops)
        )
        truth = numpy.asarray(inputs.target)
        right = [
            numpy.asarray(source.estimator.predict(inputs.features)) == truth
            for source in (inputs, hardened)
        ]
        change = right[1].astype(float) - right[0]
        clean = probe.Interval.resample(
            inputs, lambda positions: float(change[positions].mean())
        )
        detail = {
            "attacked": len(targets),
            "baseline": float(hits[0].mean()),
            "hardened": float(hits[1].mean()),
            "accuracy": {
                "baseline": float(right[0].mean()),
                "hardened": float(right[1].mean()),
                "change": clean.estimate,
                "low": clean.low,
                "high": clean.high,
            },
            "noise": self.noise,
            "epsilon": self.epsilon,
        }
        decided = self.decide(gain, self.lead(), detail)
        if decided.status is not verdict.Status.PASS:
            return decided
        return self.decide(
            clean, verdict.Lead(name="margin", value=-self.margin), detail
        )

    def lead(self) -> verdict.Lead:
        """The named threshold of the success drop.

        Returns:
            The `gain` lead: the drop's lower bound must clear zero.
        """
        return verdict.Lead(name="gain", value=0.0)
