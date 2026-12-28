"""Comparison levels, the Fellegi-Sunter model fitted by EM, and grouping.

The EM fit is Winkler's approach, not Fellegi and Sunter's (1969), who
estimate `m` and `u` by their Methods I and II (see the package docstring).
"""

from collections.abc import Sequence
import dataclasses
import logging
import math

import numpy

from scmle.assurance.ingest.entities.blocking import Pair

logger = logging.getLogger(__name__)

LEVELS = 3


MISSING = -1


DISAGREE = 0


SIMILAR = 1


AGREE = 2


SIMILAR_AT = 0.88


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Model:
    """Fitted Fellegi-Sunter parameters.

    Attributes:
        prior: Estimated share of match pairs among compared pairs.
        m: `m[field][level]` for levels disagree, similar, agree.
        u: `u[field][level]`.
        iterations: EM iterations run.
    """

    prior: float
    m: numpy.ndarray
    u: numpy.ndarray
    iterations: int

    def weights(self, levels: numpy.ndarray) -> numpy.ndarray:
        """Computes the log2 likelihood-ratio weight of each pair.

        Args:
            levels: Comparison levels, shape (pairs, fields), as
                `Resolver.compare` returns them.

        Returns:
            One weight per pair; missing fields add 0.
        """
        total = numpy.zeros(len(levels))
        for col in range(levels.shape[1]):
            seen = levels[:, col] != MISSING
            level = numpy.where(seen, levels[:, col], 0)
            ratio = numpy.log2(self.m[col][level] / self.u[col][level])
            total += numpy.where(seen, ratio, 0.0)
        return total

    @classmethod
    def fit(
        cls,
        levels: numpy.ndarray,
        iterations: int = 100,
        tol: float = 1e-8,
    ) -> "Model":
        """Fits the two-class conditional-independence model by EM.

        Starting values are fixed (m favours agreement, u favours disagreement),
        so the fit is deterministic. Parameters are floored away from 0 and 1.

        Args:
            levels: Comparison levels, shape (pairs, fields), as
                `Resolver.compare` returns them.
            iterations: Largest number of EM iterations.
            tol: Stop when no parameter moves by this much or more.

        Returns:
            The fitted model, with the number of iterations run.
        """
        pairs, fields = levels.shape
        m = numpy.tile([0.05, 0.15, 0.80], (fields, 1))
        u = numpy.tile([0.90, 0.07, 0.03], (fields, 1))
        prior = 0.05
        floor = 1e-6
        done = 0
        for step in range(1, iterations + 1):
            done = step
            log_m = numpy.full(pairs, math.log(prior))
            log_u = numpy.full(pairs, math.log(1.0 - prior))
            for col in range(fields):
                seen = levels[:, col] != MISSING
                level = numpy.where(seen, levels[:, col], 0)
                match_rates = m[col][level]
                other_rates = u[col][level]
                log_m += numpy.where(seen, numpy.log(match_rates), 0.0)
                log_u += numpy.where(seen, numpy.log(other_rates), 0.0)
            top = numpy.maximum(log_m, log_u)
            gamma = numpy.exp(log_m - top) / (
                numpy.exp(log_m - top) + numpy.exp(log_u - top)
            )
            new_prior = float(numpy.clip(gamma.mean(), floor, 1 - floor))
            new_m, new_u = m.copy(), u.copy()
            for col in range(fields):
                seen = levels[:, col] != MISSING
                for lv in range(LEVELS):
                    hit = seen & (levels[:, col] == lv)
                    gm, gu = gamma[seen].sum(), (1 - gamma[seen]).sum()
                    new_m[col][lv] = (
                        gamma[hit].sum() / gm if gm > 0 else m[col][lv]
                    )
                    new_u[col][lv] = (
                        (1 - gamma[hit]).sum() / gu if gu > 0 else u[col][lv]
                    )
            new_m = numpy.clip(new_m, floor, 1.0)
            new_u = numpy.clip(new_u, floor, 1.0)
            shift = max(
                abs(new_prior - prior),
                float(numpy.abs(new_m - m).max()),
                float(numpy.abs(new_u - u).max()),
            )
            m, u, prior = new_m, new_u, new_prior
            if shift < tol:
                break
        return cls(prior=prior, m=m, u=u, iterations=done)


class Forest:
    """Union-find over record indices, grouping linked records."""

    def __init__(self, count: int) -> None:
        """Starts with every record in its own group.

        Args:
            count: Number of records.
        """
        self.parent = list(range(count))

    def find(self, x: int) -> int:
        """Finds the root of a record's group, halving the path on the way.

        Args:
            x: A record index.

        Returns:
            The index of the group's root.
        """
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def components(self, links: Sequence[Pair]) -> list[int]:
        """Groups records into connected components of the links.

        Args:
            links: Linked record-index pairs.

        Returns:
            The group id of each record; the id is the smallest record index
            in its component.
        """
        for i, j in links:
            a, b = self.find(i), self.find(j)
            if a != b:
                self.parent[max(a, b)] = min(a, b)
        return [self.find(i) for i in range(len(self.parent))]
