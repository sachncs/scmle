"""The result of the single-feature skill test and its ledger check."""

import dataclasses
import logging
import math
from typing import Self

import numpy
import pandas

from scmle.assurance.admissibility.leakage.fitting import Fitting
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.settings import SKILL
from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Skill:
    """Single-feature skill against a permutation null.

    Attributes:
        feature: Feature name.
        skill: Observed out-of-fold skill.
        null: Mean skill over the permuted targets.
        floor: One-sided lower bound on the skill.
        p_value: Permutation p-value.
        n: Rows.
        power: Too few rows; the feature is never a suspect.
        suspect: There are enough rows, p <= alpha and the lower bound is
            above the ceiling.
        check: Ledger record.
    """

    feature: str
    skill: float
    null: float
    floor: float
    p_value: float
    n: int
    power: bool
    suspect: bool
    check: qualification.Check

    @classmethod
    def probe(
        cls,
        feature: pandas.Series,
        target: pandas.Series,
        task: str,
        cfg: Config,
        groups: pandas.Series | None = None,
        block: int | None = None,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        subset: qualification.Subset = qualification.Subset.EXPLORATION,
    ) -> Self:
        """Tests whether one feature predicts the target beyond chance.

        Args:
            feature: The feature, aligned to `target`.
            target: The outcome.
            task: `classification` or `regression`.
            cfg: Settings.
            groups: Group label per row; folds and permutations respect it.
            block: Consecutive rows per time block (permute within blocks
                and use contiguous folds); exclusive with `groups`.
            gate: Whether the detector has a current certificate.
            subset: Set the rows belong to (the exploration set for
                anything touching the target).

        Returns:
            The test, with a ledger `Check`. The feature is a suspect only
            when there are enough rows (see `Target.sufficient`); with too
            few it is `low_power` and never a suspect. The check's interval
            is None when the lower bound is -inf.

        Raises:
            ValueError: If both `groups` and `block` are given, `feature`
                and `target` differ in length, or the target is invalid
                (see `Target.vectorize`).
        """
        if len(feature) != len(target):
            logger.debug("refused a feature and target of unequal length")
            raise errors.InputError(
                "feature and target must have the same length"
            )
        fitting = Fitting.build(task, cfg, groups, block)
        name = str(feature.name)
        y = fitting.target.vectorize(target)
        x = Fitting.design(feature)
        path = f"{SKILL}.{name}"
        skill, pred, null = fitting.measure(
            x,
            y,
            path,
            lambda rng: (x, y[fitting.blocks.permute(len(y), rng)]),
        )
        p_value = Fitting.significance(skill, null)
        rng = randomness.Stream(seed=cfg.seed, component=path, index=2).spawn()
        bound = fitting.hedge(pred, y, rng)
        powered = fitting.target.sufficient(y, cfg)
        suspect = powered and p_value <= cfg.alpha and bound > cfg.skill
        decision = cls.decide(suspect, not powered, gate)
        result = (skill, null, bound, p_value)
        check = cls.summarize(path, cfg, result, len(y), decision, subset)
        return cls(
            feature=name,
            skill=skill,
            null=float(numpy.mean(null)),
            floor=bound,
            p_value=p_value,
            n=len(y),
            power=not powered,
            suspect=suspect,
            check=check,
        )

    @staticmethod
    def decide(
        suspect: bool, weak: bool, gate: certificates.Authority
    ) -> qualification.Decision:
        """Chooses the decision of a leakage test, demoted when not certified.

        Args:
            suspect: Whether the test called the feature a suspect.
            weak: Whether there were too few rows.
            gate: Whether the detector may gate.

        Returns:
            `quarantine` for a suspect, `warn` for low power, `pass`
            otherwise; a quarantine is lowered to a warning unless `gate` is
            gating.
        """
        if suspect:
            raw = qualification.Decision.QUARANTINE
        elif weak:
            raw = qualification.Decision.WARN
        else:
            raw = qualification.Decision.PASS
        return gate.demote(raw)

    @staticmethod
    def summarize(
        path: str,
        cfg: Config,
        result: tuple[float, list[float], float, float],
        n: int,
        decision: qualification.Decision,
        subset: qualification.Subset,
    ) -> qualification.Check:
        """Writes the ledger check of one skill test.

        Args:
            path: Seed path of the test, also its check id.
            cfg: Settings (`seed`).
            result: The observed skill, the permuted skills, the lower bound
                and the p-value.
            n: Rows tested.
            decision: The test's decision.
            subset: Set the rows belong to.

        Returns:
            The check; its interval is None when the lower bound is -inf.
        """
        skill, null, bound, p_value = result
        return qualification.Check(
            identifier=path,
            null=(
                "the feature has no predictive skill beyond a target permuted "
                "within its blocks"
            ),
            statistic=skill,
            p_value=p_value,
            interval=(bound, max(skill, bound))
            if math.isfinite(bound)
            else None,
            effect=skill - float(numpy.mean(null)),
            n=n,
            decision=decision,
            subset=subset,
            seeds=randomness.Stream(
                seed=cfg.seed, component=path, index=1
            ).path(),
            tier=qualification.Tier.UNVERIFIED,
        )
