"""The joint specification-curve test against permuted targets."""

import dataclasses
import itertools
import logging
import operator
from typing import Any
from typing import ClassVar

import numpy

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import controls
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness.stability import estimation
from scmle.assurance.robustness.stability import preparation
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Curve:
    """Joint test of the whole specification curve against permuted targets.

    Attributes:
        permutations: Number of permuted curves.
        median: Observed median absolute effect.
        significant: Observed share of specifications with p <= 0.05.
        p_median: Permutation p-value of the median absolute effect:
            ``(1 + #{permuted >= observed}) / (permutations + 1)``.
        p_share: The same for the share significant.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={"pvalues": {"p_median": "median", "p_share": "share"}}
    )

    permutations: int
    median: float
    significant: float
    p_median: float
    p_share: float

    def encode(self) -> dict[str, Any]:
        """Converts the test to a JSON-ready dictionary.

        Returns:
            The fields by name.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @staticmethod
    def summarize(
        pair: preparation.Pair, grid: multiverse.Grid
    ) -> tuple[float, float]:
        """Summarises the specification curve.

        Specifications with fewer than `MIN_PAIRS` pairs, or a constant
        feature or target, are left out.

        Args:
            pair: The feature (NaN where missing) and target codes.
            grid: The specifications.

        Returns:
            (median absolute Spearman rho, share of specifications with
            p <= `SIGNIFICANCE`). Both are 0 when no specification is usable.
        """
        effects, flags = [], []
        for spec in grid.specs:
            prepared = pair.prepare(spec)
            feature, target = prepared.feature, prepared.target
            if (
                len(feature) < preparation.MIN_PAIRS
                or numpy.ptp(feature) == 0.0
                or numpy.ptp(target) == 0.0
            ):
                continue
            outcome = bivariate.Spearman().calculate(feature, target)
            effects.append(abs(outcome.effect))
            flags.append(outcome.p <= estimation.SIGNIFICANCE)
        if not effects:
            return 0.0, 0.0
        return float(numpy.median(effects)), float(numpy.mean(flags))

    @classmethod
    def specify(
        cls,
        pair: preparation.Pair,
        grid: multiverse.Grid,
        seed: int,
        finding: str,
        *,
        permutations: int,
        strata: numpy.ndarray | None = None,
    ) -> "Curve":
        """Specification-curve test by permuting the target within strata.

        The permutation is exact under exchangeability within strata (global
        when `strata` is None); clustered or temporal data must pass strata.

        Args:
            pair: The feature (NaN where missing) and target codes.
            grid: The specifications.
            seed: Run seed.
            finding: Name of the finding, part of the permutation stream's
                name.
            permutations: Number of permuted curves.
            strata: Labels within which the target is permuted, or None.

        Returns:
            The observed curve statistics and their permutation p-values, each
            ``(1 + #{permuted >= observed}) / (permutations + 1)``.

        Raises:
            InputError: If `permutations` is not an integer of at least 1.
        """
        qualification.Field(name="permutations").count(permutations, minimum=1)
        median, share = cls.summarize(pair, grid)
        rng = randomness.Stream(
            seed=seed, component=f"f6.curve.{finding}", index=0
        ).spawn()
        curves = list(
            map(
                operator.call,
                itertools.repeat(
                    lambda: cls.summarize(
                        dataclasses.replace(
                            pair,
                            target=controls.Shuffle(
                                rng=rng, strata=strata
                            ).permute(pair.target),
                        ),
                        grid,
                    ),
                    permutations,
                ),
            )
        )
        medians = [curve[0] for curve in curves]
        shares = [curve[1] for curve in curves]
        logger.debug("curve test over %d permutations", permutations)
        return cls(
            permutations=permutations,
            median=median,
            significant=share,
            p_median=(1.0 + sum(m >= median - 1e-12 for m in medians))
            / (permutations + 1.0),
            p_share=(1.0 + sum(s >= share - 1e-12 for s in shares))
            / (permutations + 1.0),
        )
