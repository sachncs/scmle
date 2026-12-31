"""The stability verdict of a finding and the certificate gate."""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging
import math
import sys
import time
from typing import Any

import numpy

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness.stability import estimation
from scmle.assurance.robustness.stability import permutation
from scmle.assurance.robustness.stability import preparation
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stability:
    """The stability verdict for one finding.

    Attributes:
        name: The finding (feature name).
        status: `stable`, `fragile` or `not_evaluable`.
        reason: Why, in one sentence.
        headline: Effect under the default specification, or None.
        numbers: Median, sign share, size ratio and interval share.
        specs: Per-specification estimates (the specification curve).
        skipped: (specification hash, reason) for specifications not run.
        attribution: Per-choice option means and eta squared.
        curve: Joint specification-curve test, or None.
        check: The `Check` record, or None when not evaluable.
    """

    name: str
    status: str
    reason: str
    headline: float | None
    numbers: dict[str, float | None]
    specs: tuple[estimation.Variant, ...]
    skipped: tuple[tuple[str, str], ...]
    attribution: dict[str, dict[str, Any]]
    curve: permutation.Curve | None
    check: qualification.Check | None

    def encode(self) -> dict[str, Any]:
        """Converts the verdict to a JSON-ready dictionary.

        Returns:
            The fields by name, with non-finite `numbers` written as None,
            `specs` and `skipped` as lists and nested records as
            dictionaries (or None).
        """
        numbers = {
            k: (v if v is not None and math.isfinite(v) else None)
            for k, v in self.numbers.items()
        }
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "headline": self.headline,
            "numbers": numbers,
            "specs": [s.encode() for s in self.specs],
            "skipped": [list(item) for item in self.skipped],
            "attribution": self.attribution,
            "curve": None if self.curve is None else self.curve.encode(),
            "check": None if self.check is None else self.check.encode(),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """One finding re-run over the declared grid under the survival rule.

    Attributes:
        name: The finding, used in keys and reports.
        values: Feature values (NaN where missing), one per exploration row;
            stored as a float array.
        codes: Target codes, same length; stored as a float array.
        grid: The specifications.
        seed: Run seed.
        rule: Survival thresholds.
        bootstrap: Resamples per specification.
        strata: Group or block labels for the bootstrap and the curve test.
        permutations: Permuted curves for the joint specification-curve
            test; 0 skips it.
        gate: Whether a current certificate lets a `fragile` verdict
            quarantine the finding from confirmation.
    """

    name: str
    values: numpy.ndarray
    codes: numpy.ndarray
    grid: multiverse.Grid
    seed: int
    rule: estimation.Thresholds = estimation.DEFAULT_RULE
    bootstrap: int = estimation.BOOTSTRAP
    strata: numpy.ndarray | None = None
    permutations: int = 0
    gate: certificates.Authority = certificates.Authority.DESCRIPTIVE

    def __post_init__(self) -> None:
        """Stores the values and codes as float arrays of one length.

        Raises:
            InputError: If `values` and `codes` differ in length.
        """
        values = numpy.asarray(self.values, dtype=float)
        codes = numpy.asarray(self.codes, dtype=float)
        if len(values) != len(codes):
            logger.debug("stability refused: x and y differ in length")
            raise errors.InputError("x and y must have one entry per row")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "codes", codes)

    def run(
        self,
        *,
        cache: multiverse.Memo | None = None,
        budget: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> Stability:
        """Re-runs the finding over the grid and applies the survival rule.

        Args:
            cache: Optional result cache, for resuming.
            budget: Seconds allowed for this finding.
            clock: Monotonic clock, replaceable in tests.

        Returns:
            The verdict. Fewer than `MIN_SPECS` estimates give
            `not_evaluable`, with no curve test and no `Check`.
        """
        pair = preparation.Pair.whole(self.values, self.codes)
        ran = multiverse.Sweep.run(
            self.grid,
            lambda spec: pair.estimate(
                spec, self.seed, self.name, self.strata, self.bootstrap
            ),
            finding=self.name,
            seed=self.seed,
            cache=cache,
            budget=budget,
            clock=clock,
        )
        return self.judge(ran)

    def judge(self, ran: multiverse.Sweep) -> Stability:
        """Applies the survival rule to the estimates the grid produced.

        Args:
            ran: The per-specification estimates and the skipped
                specifications.

        Returns:
            The verdict, with the curve test and the `Check` unless it is
            `not_evaluable`.
        """
        effects = tuple(
            estimation.Variant(
                sha256=spec.sha256,
                choices=spec.encode(),
                effect=ran.results[spec.sha256].get("effect"),
                low=ran.results[spec.sha256].get("low"),
                high=ran.results[spec.sha256].get("high"),
            )
            for spec in self.grid.specs
            if spec.sha256 in ran.results
        )
        default = self.grid.default.sha256
        headline = next(
            (e.effect for e in effects if e.sha256 == default), None
        )
        estimates = estimation.Estimates(variants=effects)
        status, reason, numbers = estimates.verdict(headline, self.rule)
        curve = None
        if self.permutations > 0 and status != estimation.NOT_EVALUABLE:
            curve = permutation.Curve.specify(
                preparation.Pair.whole(self.values, self.codes),
                self.grid,
                self.seed,
                self.name,
                permutations=self.permutations,
                strata=self.strata,
            )
        logger.info("finding stability decided: %s", status)
        return Stability(
            name=self.name,
            status=status,
            reason=reason,
            headline=headline,
            numbers=numbers,
            specs=effects,
            skipped=ran.skipped,
            attribution=estimates.attribution(),
            curve=curve,
            check=self.certify(effects, numbers, status, curve),
        )

    def certify(
        self,
        effects: Sequence[estimation.Variant],
        numbers: dict[str, float | None],
        status: str,
        curve: permutation.Curve | None,
    ) -> qualification.Check | None:
        """Builds the `Check` record of a stability verdict.

        Args:
            effects: One entry per evaluated specification.
            numbers: Median, sign share, size ratio and interval share.
            status: `stable`, `fragile` or `not_evaluable`.
            curve: The joint specification-curve test, or None.

        Returns:
            None when the finding is `not_evaluable`; otherwise the check,
            whose interval is the envelope of the perturbation intervals, or
            the median effect itself when neither an interval nor a p-value
            exists.
        """
        if status == estimation.NOT_EVALUABLE:
            return None
        lows = [e.low for e in effects if e.low is not None]
        highs = [e.high for e in effects if e.high is not None]
        envelope = (min(lows), max(highs)) if lows and highs else None
        p_value = None if curve is None else curve.p_median
        effect = float(numbers["median"] or 0.0)
        if p_value is None and envelope is None:
            envelope = (effect, effect)
        return qualification.Check(
            identifier=f"{estimation.DETECTOR_ID}:{self.name}",
            null="the finding's sign and size are unaffected by "
            "the declared analysis choices",
            statistic=float(numbers["sign_share"] or 0.0),
            p_value=p_value,
            interval=envelope,
            effect=effect,
            n=len(self.values),
            decision=(
                qualification.Decision.PASS
                if status == estimation.STABLE
                else self.gate.demote(qualification.Decision.QUARANTINE)
            ),
            subset=qualification.Subset.EXPLORATION,
            seeds=randomness.Stream(
                seed=self.seed, component=f"f6.stability.{self.name}", index=0
            ).path(),
            tier=qualification.Tier.UNVERIFIED,
        )

    @classmethod
    def fingerprint(cls) -> str:
        """Hashes the multiverse and stability sources.

        The stability sources are its preparation, estimation, permutation
        and assessment modules.

        Returns:
            The code hash that keys the stability certificates.
        """
        return hashing.Code(
            objects=(
                multiverse,
                preparation,
                estimation,
                permutation,
                sys.modules[cls.__module__],
            )
        ).digest()

    @classmethod
    def adjudication(
        cls, store: certificates.Store | None
    ) -> certificates.Authority:
        """Decides whether stability verdicts may act.

        Args:
            store: The certificate store, or None when there is none.

        Returns:
            `GATING` only when every defect type in `DEFECT_TYPES` has a
            passing certificate for the current code; `DESCRIPTIVE`
            otherwise, including when `store` is None.
        """
        if store is None:
            return certificates.Authority.DESCRIPTIVE
        digest = cls.fingerprint()
        for defect in estimation.DEFECT_TYPES:
            if store.status(estimation.DETECTOR_ID, digest, defect) is not (
                certificates.Authority.GATING
            ):
                return certificates.Authority.DESCRIPTIVE
        return certificates.Authority.GATING
