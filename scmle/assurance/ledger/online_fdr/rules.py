"""e-LOND, online e-BH, alpha-spending, LORD++, SAFFRON, one-decision rules."""

from fractions import Fraction
import logging
import math
from typing import Any
from typing import Self

from scmle.assurance.ledger import budget
from scmle.assurance.ledger.online_fdr import tester
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Calibrated(tester.Tester):
    """Shared parts of the e-value rules: the calibrator and the wealth.

    e-LOND, online e-BH and alpha-spending all read an e-value (a p-value is
    calibrated into one), all assign the share ``alpha * gamma_t`` of the
    level to hypothesis ``t`` before its evidence is seen, and all report as
    wealth the share ``alpha * (1 - sum_{i <= t} gamma_i)`` not yet assigned,
    which is the remaining budget a caller may query.

    Attributes:
        calibrator: The p-to-e calibrator.
    """

    def __init__(
        self,
        alpha: Any,
        discount: tester.Discount | None = None,
        kappa: float = tester.DEFAULT_KAPPA,
    ) -> None:
        """Creates the rule.

        Args:
            alpha: Target error level in [0, 1].
            discount: The discount sequence (default ``1 / (j (j + 1))``).
            kappa: The p-to-e calibrator parameter, strictly between 0 and 1.

        Raises:
            ValueError: If `kappa` is not strictly between 0 and 1.
        """
        super().__init__(alpha, discount)
        self.calibrator = tester.Calibrator(kappa=kappa)

    @classmethod
    def configure(cls, settings: Any, discount: tester.Discount) -> Self:
        """Builds the rule from its settings (`settings.Settings`).

        Args:
            settings: The rule's settings; their ``alpha`` and ``kappa``.
            discount: The discount sequence derived from their horizon.

        Returns:
            The rule.
        """
        return cls(settings.alpha, discount, settings.kappa)

    def wealth(self, state: tester.State) -> Fraction:
        """Computes ``alpha * (1 - sum_{i <= t} gamma_i)``.

        Args:
            state: The state after ``t`` tests.

        Returns:
            The share of the level not yet assigned to any hypothesis.
        """
        return self.alpha * (1 - self.discount.cumulative(state.tests))

    def read(self, evidence: tester.Evidence) -> float:
        """Reads the e-value, calibrating a p-value only when none is given.

        Args:
            evidence: The evidence of the hypothesis.

        Returns:
            The e-value the rule uses.

        Raises:
            ValueError: If the evidence holds neither value (`Evidence`
                forbids this).
        """
        if evidence.e is not None:
            return evidence.e
        if evidence.p is not None:
            return self.calibrator.calibrate(evidence.p)
        raise errors.InputError(  # pragma: no cover - Evidence forbids this
            "evidence needs a p-value or an e-value"
        )

    def agrees(self, evidence: tester.Evidence) -> bool:
        """Checks that a stored e-value is the calibrated p-value.

        Args:
            evidence: The stored evidence; it is checked only when it holds
                both a p-value and an e-value.

        Returns:
            Whether the e-value is within ``TOLERANCE * max(1, f(p))`` of the
            calibrated value ``f(p)``.
        """
        if evidence.p is None or evidence.e is None:
            return True
        return self.calibrator.agrees(evidence.p, evidence.e)

    def decide(
        self, level: Fraction, evidence: tester.Evidence
    ) -> tuple[bool, bool, float | None]:
        """Rejects when ``e >= 1 / level`` (exactly, ``e * level >= 1``).

        Args:
            level: The level assigned to the hypothesis.
            evidence: Its evidence; a p-value is calibrated into an e-value
                only when no e-value is given.

        Returns:
            Whether it is rejected, False (these rules have no candidates)
            and the e-value used.
        """
        e_value = self.read(evidence)
        return Fraction(e_value) * level >= 1, False, e_value


class Lond(Calibrated):
    """e-LOND: FDR control under arbitrary dependence from valid e-values."""

    name = tester.ELOND
    guarantee = tester.Guarantee(
        statement=(
            "FDR <= alpha at every time, under arbitrary dependence between "
            "the e-values"
        ),
        assumptions=(
            "every true null has an e-value with E[e] <= 1",
            "hypotheses are fixed in advance, not chosen from earlier results",
            (
                "p-values are converted with a calibrator and must be "
                "super-uniform: P(p <= s) <= s"
            ),
            "the discount sequence is fixed and sums to at most one",
        ),
        citation=(
            "Xu and Ramdas, Online multiple testing with e-values, "
            "arXiv:2311.06412v1, Theorem 1; calibrator: Vovk and Wang, "
            "Ann. Statist. 49(3), 2021"
        ),
        verified=True,
        dependence="arbitrary",
    )

    def level(self, state: tester.State) -> Fraction:
        """Computes ``alpha * gamma_t * (|R_{t-1}| + 1)``.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The level of the next hypothesis.
        """
        return (
            self.alpha
            * self.discount.weight(state.tests + 1)
            * (len(state.rejections) + 1)
        )


class Ebh(Calibrated):
    """Online e-BH: SupFDR control under arbitrary dependence; beats e-LOND.

    With ``k*_t`` the largest ``k`` in ``1..t`` such that
    ``sum_{j <= t} 1{e_j >= 1 / (k alpha gamma_j)} >= k`` (zero if none), the
    rejection set after ``t`` hypotheses is
    ``R_t = {i <= t: e_i >= 1 / (k*_t alpha gamma_i)}``. Adding a hypothesis
    can only raise every count, so ``k*_t`` never decreases and an earlier
    hypothesis, once rejected, stays rejected; it may also be rejected later
    than it arrived (`Step.added`). Hypothesis ``t`` is rejected whenever
    e-LOND would reject it, because the e-LOND count ``k = |R_{t-1}| + 1`` is
    then attained, so `level` reports the e-LOND level as the level the
    hypothesis is sure to be judged at; the decision itself uses every
    e-value so far.
    """

    name = tester.EBH
    guarantee = tester.Guarantee(
        statement=(
            "SupFDR <= alpha, so FDR <= alpha at fixed and stopping times, "
            "under arbitrary dependence between the e-values"
        ),
        assumptions=(
            "every true null has an e-value with E[e] <= 1",
            "hypotheses are fixed in advance, not chosen from earlier results",
            (
                "p-values are converted with a calibrator and must be "
                "super-uniform: P(p <= s) <= s"
            ),
            "the discount sequence is fixed and sums to at most one",
        ),
        citation=(
            "Fischer, Xu and Ramdas, An online generalization of the "
            "(e-)Benjamini-Hochberg procedure, arXiv:2407.20683, Section 2, "
            "eqs. (6)-(7) and Theorem 2.2; Section 2.2 shows it uniformly "
            "improves e-LOND"
        ),
        verified=True,
        dependence="arbitrary",
    )

    def level(self, state: tester.State) -> Fraction:
        """Computes the e-LOND level ``alpha * gamma_t * (|R_{t-1}| + 1)``.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The level at which the next hypothesis is sure to be judged.
        """
        return (
            self.alpha
            * self.discount.weight(state.tests + 1)
            * (len(state.rejections) + 1)
        )

    def select(self, values: tuple[Fraction, ...]) -> tuple[int, ...]:
        """Computes the online e-BH rejection set from every e-value so far.

        Hypothesis ``j`` counts towards ``k`` once ``k`` reaches its need
        ``ceil(1 / (e_j alpha gamma_j))``, so ``k*`` is the largest ``k`` with
        at least ``k`` needs at most ``k``.

        Args:
            values: The exact e-values of hypotheses ``1..t``, in order.

        Returns:
            The 1-based indices of ``R_t``, increasing.
        """
        needs: list[int | None] = []
        for index, value in enumerate(values, start=1):
            share = value * self.alpha * self.discount.weight(index)
            needs.append(None if share <= 0 else math.ceil(1 / share))
        ordered = sorted(n for n in needs if n is not None)
        best = 0
        for count, need in enumerate(ordered, start=1):
            if need <= count:
                best = count
        return tuple(
            index
            for index, need in enumerate(needs, start=1)
            if need is not None and need <= best
        )

    def step(
        self, state: tester.State, evidence: tester.Evidence
    ) -> tester.Step:
        """Tests the next hypothesis and updates the whole rejection set.

        Args:
            state: State after the previous hypothesis.
            evidence: The p-value or e-value of the next hypothesis.

        Returns:
            The step; `rejected` is the decision on this hypothesis and
            `added` lists earlier hypotheses rejected only now. A hypothesis
            with ``gamma_t = 0`` can neither be rejected nor move ``k*``; it
            is marked `exhausted` and the refusal is logged.

        Raises:
            InvariantError: If an earlier rejection would be withdrawn or the
                wealth would turn negative.
        """
        level = self.level(state)
        e_value = self.read(evidence)
        time = state.tests + 1
        if level == 0:
            self.refuse(time)
        values = (*state.evidence, Fraction(e_value))
        chosen = self.select(values)
        if not set(state.rejections) <= set(chosen):
            raise tester.InvariantError(
                f"online e-BH would withdraw a rejection at test {time}"
            )
        moved = tester.State(
            tests=time,
            rejections=chosen,
            spent=state.spent + level,
            evidence=values,
        )
        after = self.wealth(moved)
        if after < 0:
            raise tester.InvariantError(
                f"wealth would be negative at test {time}"
            )
        earlier = set(state.rejections)
        return tester.Step(
            level=level,
            rejected=time in chosen,
            candidate=False,
            e_value=e_value,
            wealth_before=self.wealth(state),
            wealth_after=after,
            state=moved,
            exhausted=level == 0,
            added=tuple(i for i in chosen if i != time and i not in earlier),
        )


class Spending(Calibrated):
    """Alpha-spending over e-values: family-wise error control.

    Hypothesis ``t`` gets the level ``alpha * gamma_t``, fixed before any
    evidence and independent of every earlier decision, and is rejected when
    ``e_t >= 1 / (alpha gamma_t)``. By Markov's inequality each true null is
    rejected with probability at most ``alpha gamma_t E[e_t] <= alpha
    gamma_t``, and by the union bound the probability of any false rejection
    is at most ``alpha sum_t gamma_t <= alpha``, under arbitrary dependence.
    Because a rejection never raises a later level, true discoveries cannot
    loosen it; this is why promotion decisions are given their own stream of
    this rule (risk 4.1 of plan/research/related_work.md) instead of sharing
    the e-LOND stream, whose level grows with every rejection. PROMOTE
    (Benhamou et al., arXiv:2611.03384, full text as summarised in critic
    note C.1 of plan/research/related_work.md) gates promotion the same way:
    a weighted online Bonferroni allocation (masses summing to at most one,
    no wealth recycling) with a Ville bound on each anytime-valid stream, so
    it controls FWER, not FDR. This rule applies that allocation to each
    challenger's final e-value, with Markov's inequality in place of Ville's.
    """

    name = tester.SPENDING
    guarantee = tester.Guarantee(
        statement=(
            "FWER <= alpha over every decision, under arbitrary dependence "
            "between the e-values"
        ),
        assumptions=(
            "every true null has an e-value with E[e] <= 1",
            "hypotheses are fixed in advance, not chosen from earlier results",
            (
                "p-values are converted with a calibrator and must be "
                "super-uniform: P(p <= s) <= s"
            ),
            "the discount sequence is fixed and sums to at most one",
        ),
        citation=(
            "Markov's inequality and the union bound (derived in the class "
            "docstring); calibrator: Vovk and Wang, Ann. Statist. 49(3), 2021"
        ),
        verified=True,
        dependence="arbitrary",
    )

    def level(self, state: tester.State) -> Fraction:
        """Computes ``alpha * gamma_t``, whatever was rejected before.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The level of the next hypothesis.
        """
        return self.alpha * self.discount.weight(state.tests + 1)


class Credited(tester.Tester):
    """Shared parts of the p-value rules: initial wealth `w0` and credit.

    Attributes:
        w0: The initial wealth.
    """

    def __init__(
        self,
        alpha: Any,
        discount: tester.Discount | None = None,
        w0: Any = None,
    ) -> None:
        """Creates the rule.

        Args:
            alpha: Target FDR level in [0, 1].
            discount: The discount sequence (default ``1 / (j (j + 1))``).
            w0: Initial wealth; defaults to ``alpha / 2`` (the papers).

        Raises:
            ValueError: If `w0` is outside [0, alpha].
        """
        super().__init__(alpha, discount)
        start = self.alpha / 2 if w0 is None else self.rational(w0, "w0")
        if not 0 <= start <= self.alpha:
            raise errors.InputError("w0 must be within [0, alpha]")
        self.w0 = start

    @classmethod
    def configure(cls, settings: Any, discount: tester.Discount) -> Self:
        """Builds the rule from its settings (`settings.Settings`).

        Args:
            settings: The rule's settings; their ``alpha`` and ``w0``.
            discount: The discount sequence derived from their horizon.

        Returns:
            The rule.
        """
        return cls(settings.alpha, discount, settings.w0)

    def credit(self, state: tester.State) -> Fraction:
        """Computes ``w0 + (alpha - w0) 1[R >= 1] + alpha * max(R - 1, 0)``.

        Args:
            state: The state to measure; ``R`` is its number of rejections.

        Returns:
            The initial wealth plus the reward for the rejections so far.
        """
        rejected = len(state.rejections)
        first = (self.alpha - self.w0) if rejected >= 1 else Fraction(0)
        return self.w0 + first + self.alpha * max(rejected - 1, 0)

    def read(self, evidence: tester.Evidence) -> Fraction:
        """Reads the exact p-value, which these rules need.

        Args:
            evidence: The evidence of the hypothesis.

        Returns:
            The p-value as an exact fraction.

        Raises:
            ValueError: If the evidence has no p-value.
        """
        if evidence.p is None:
            raise errors.InputError(f"{self.name} needs a p-value")
        return Fraction(evidence.p)


class Lord(Credited):
    """LORD++: FDR control for independent p-values."""

    name = tester.LORD_PLUS_PLUS
    guarantee = tester.Guarantee(
        statement="FDR <= alpha at every time for independent p-values",
        assumptions=(
            (
                "the true-null p-values are mutually independent and "
                "independent of the non-null p-values"
            ),
            "each true-null p-value is super-uniform",
            "no guarantee under dependence",
        ),
        citation=(
            "Ramdas, Yang, Wainwright and Jordan, NeurIPS 2017, "
            "arXiv:1710.00499, eq. (5) and Theorem 1; onlineFDR 2.20.0 manual"
        ),
        verified=True,
        dependence="independent",
    )

    def level(self, state: tester.State) -> Fraction:
        """Computes the level from equation (5) of the paper.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The level of the next hypothesis.
        """
        time = state.tests + 1
        total = self.w0 * self.discount.weight(time)
        for position, moment in enumerate(state.rejections):
            gap = self.discount.weight(time - moment)
            total += (
                self.alpha - self.w0 if position == 0 else self.alpha
            ) * gap
        return total

    def wealth(self, state: tester.State) -> Fraction:
        """Computes the credit earned minus the level spent.

        Args:
            state: The state to measure.

        Returns:
            The wealth in `state`.
        """
        return self.credit(state) - state.spent

    def decide(
        self, level: Fraction, evidence: tester.Evidence
    ) -> tuple[bool, bool, float | None]:
        """Rejects when ``p <= level``.

        Args:
            level: The level assigned to the hypothesis.
            evidence: Its evidence, which must hold a p-value (a missing one
                is refused with a `ValueError` by `read`).

        Returns:
            Whether it is rejected, False (LORD++ has no candidates) and
            None (no e-value is used).
        """
        return self.read(evidence) <= level, False, None


class Saffron(Credited):
    """SAFFRON: adaptive FDR control for independent p-values."""

    name = tester.SAFFRON
    guarantee = tester.Guarantee(
        statement="FDR <= alpha at every time for independent p-values",
        assumptions=(
            (
                "the true-null p-values are mutually independent and "
                "independent of the non-null p-values"
            ),
            "each true-null p-value is super-uniform",
            "levels are monotone functions of past rejections and candidates",
            "no guarantee under dependence",
        ),
        citation=(
            "Ramdas, Zrnic, Wainwright and Jordan, ICML 2018, "
            "arXiv:1802.09098, Section 2.3 and Theorem 1(d); onlineFDR "
            "2.20.0 manual"
        ),
        verified=True,
        dependence="independent",
    )

    def __init__(
        self,
        alpha: Any,
        discount: tester.Discount | None = None,
        w0: Any = None,
        lam: Any = tester.DEFAULT_LAMBDA,
    ) -> None:
        """Creates the rule.

        Args:
            alpha: Target FDR level in [0, 1].
            discount: The discount sequence (default ``1 / (j (j + 1))``).
            w0: Initial wealth; defaults to ``alpha / 2``.
            lam: The candidate threshold, strictly between 0 and 1.

        Raises:
            ValueError: If `lam` is not strictly between 0 and 1.
        """
        super().__init__(alpha, discount, w0)
        threshold = budget.Amount(name="lambda").exact(lam)
        if not 0 < threshold < 1:
            raise errors.InputError("lambda must be strictly between 0 and 1")
        self.lam = threshold

    @classmethod
    def configure(cls, settings: Any, discount: tester.Discount) -> Self:
        """Builds the rule from its settings (`settings.Settings`).

        Args:
            settings: The rule's settings; their ``alpha``, ``w0`` and
                ``lam``.
            discount: The discount sequence derived from their horizon.

        Returns:
            The rule.
        """
        return cls(settings.alpha, discount, settings.w0, settings.lam)

    def level(self, state: tester.State) -> Fraction:
        """Computes ``min(lambda, (1 - lambda) * (...))`` from Section 2.3.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The level of the next hypothesis.
        """
        time = state.tests + 1
        seen = state.candidates
        total = self.w0 * self.discount.weight(time - len(seen))
        for position, moment in enumerate(state.rejections):
            after = sum(1 for c in seen if c > moment)
            gap = self.discount.weight(time - moment - after)
            total += (
                self.alpha - self.w0 if position == 0 else self.alpha
            ) * gap
        return min(self.lam, (1 - self.lam) * total)

    def wealth(self, state: tester.State) -> Fraction:
        """Computes ``(1 - lambda) * credit`` minus the level spent.

        Only non-candidates are charged to the level spent.

        Args:
            state: The state to measure.

        Returns:
            The wealth in `state`.
        """
        return (1 - self.lam) * self.credit(state) - state.spent

    def decide(
        self, level: Fraction, evidence: tester.Evidence
    ) -> tuple[bool, bool, float | None]:
        """Marks a candidate when ``p <= lambda``, a rejection ``p <= level``.

        Args:
            level: The level assigned to the hypothesis.
            evidence: Its evidence, which must hold a p-value (a missing one
                is refused with a `ValueError` by `read`).

        Returns:
            Whether it is rejected, whether it is a candidate, and None (no
            e-value is used).
        """
        p = self.read(evidence)
        return p <= level, p <= self.lam, None

    def expend(
        self, state: tester.State, level: Fraction, candidate: bool
    ) -> Fraction:
        """Computes the level spent; candidates cost nothing.

        Args:
            state: The state before the test.
            level: The level the test was given.
            candidate: Whether the test was a candidate.

        Returns:
            The spent total unchanged for a candidate, otherwise increased by
            the level.
        """
        return state.spent if candidate else state.spent + level


class Unadjusted(Credited):
    """No correction: every decision is a plain p-value test at alpha.

    The level never depends on earlier decisions and nothing is spent, so
    the rule never refuses a decision. It is the rule of the `off` ledger
    mode, the baseline of a project that adjusts for nothing.
    """

    name = tester.UNADJUSTED
    guarantee = tester.Guarantee(
        statement=(
            "P(false rejection) <= alpha for each decision alone; nothing "
            "bounds the errors across decisions"
        ),
        assumptions=(
            "every true null has a super-uniform p-value: P(p <= s) <= s",
        ),
        citation=(
            "the definition of a super-uniform p-value, applied at s = alpha"
        ),
        verified=True,
        dependence="arbitrary",
    )

    def level(self, state: tester.State) -> Fraction:  # noqa: ARG002 -- the level is fixed; the signature is the base class's
        """Gives the fixed level of every decision.

        Args:
            state: The state after the previous decision (unused).

        Returns:
            ``alpha``.
        """
        return self.alpha

    def wealth(self, state: tester.State) -> Fraction:  # noqa: ARG002 -- nothing is spent; the signature is the base class's
        """Gives the level still available, which is never used up.

        Args:
            state: The state to measure (unused).

        Returns:
            ``alpha``.
        """
        return self.alpha

    def decide(
        self, level: Fraction, evidence: tester.Evidence
    ) -> tuple[bool, bool, float | None]:
        """Rejects when the exact p-value is at most the level.

        Args:
            level: The level of the decision.
            evidence: Its evidence, which must hold a p-value (a missing one
                is refused with a `ValueError` by `read`).

        Returns:
            Whether it is rejected, False (no candidates) and None (no
            e-value is used).
        """
        return self.read(evidence) <= level, False, None


class Separate(Calibrated):
    """A valid e-value per decision, each tested alone against 1 / alpha.

    Every decision gets the whole level ``alpha`` and is rejected when
    ``e >= 1 / alpha``. By Markov's inequality a true null is rejected with
    probability at most ``alpha E[e] <= alpha``. No wealth is shared: a
    decision neither spends nor earns level for any other, so nothing bounds
    the errors across decisions. It is the rule of the `decisions` ledger
    mode.
    """

    name = tester.SEPARATE
    guarantee = tester.Guarantee(
        statement=(
            "P(false rejection) <= alpha for each decision alone, under "
            "arbitrary dependence; nothing bounds the errors across decisions"
        ),
        assumptions=(
            "every true null has an e-value with E[e] <= 1",
            (
                "p-values are converted with a calibrator and must be "
                "super-uniform: P(p <= s) <= s"
            ),
        ),
        citation=(
            "Markov's inequality, P(e >= 1 / alpha) <= alpha E[e]; "
            "calibrator: Vovk and Wang, Ann. Statist. 49(3), 2021"
        ),
        verified=True,
        dependence="arbitrary",
    )

    def level(self, state: tester.State) -> Fraction:  # noqa: ARG002 -- the level is fixed; the signature is the base class's
        """Gives the whole level to every decision.

        Args:
            state: The state after the previous decision (unused).

        Returns:
            ``alpha``.
        """
        return self.alpha

    def wealth(self, state: tester.State) -> Fraction:  # noqa: ARG002 -- no wealth is shared; the signature is the base class's
        """Gives the level the next decision gets, which is never used up.

        Args:
            state: The state to measure (unused).

        Returns:
            ``alpha``.
        """
        return self.alpha
