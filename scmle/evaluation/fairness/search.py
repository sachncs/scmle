"""C22: a directed search for discriminatory inputs (Aequitas).

An input is discriminatory when changing only its sensitive column changes
the model's decision ([59], the individual discrimination of [58]).
Aequitas [60] searches the input domain at random first (global), then
perturbs the discriminatory inputs it found (local), since such inputs
cluster. AIF360 has no input search, so the search is scmle's (decision
L3); ADF [61], the gradient-guided variant for neural networks, needs
gradients the framework process does not load (no torch), so only the
black-box Aequitas search runs.
"""

import dataclasses
import logging
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Domain:
    """The input domain the search draws from: the evaluation rows.

    AIF360 gap: AIF360 searches no input domain, so the domain is held
    here.

    Attributes:
        rows: The evaluation features.
        sensitive: The sensitive columns.
        levels: Every level each sensitive column takes, in column order.
        movable: The non-sensitive columns.
    """

    rows: pandas.DataFrame
    sensitive: tuple[str, ...]
    levels: tuple[tuple[audit.Level, ...], ...]
    movable: tuple[str, ...]

    @classmethod
    def read(
        cls, features: pandas.DataFrame, sensitive: tuple[str, ...]
    ) -> Self:
        """Reads the domain of the evaluation rows.

        Args:
            features: The evaluation features.
            sensitive: The sensitive columns.

        Returns:
            The domain.

        Raises:
            InputError: When no feature lies beside the sensitive columns.
        """
        movable = tuple(c for c in features.columns if c not in sensitive)
        if not movable:
            logger.debug("refused: no feature beside the sensitive columns")
            raise errors.InputError("no feature beside the sensitive columns")
        levels = tuple(
            tuple(features[name].dropna().unique()) for name in sensitive
        )
        return cls(
            rows=features.reset_index(drop=True),
            sensitive=sensitive,
            levels=levels,
            movable=movable,
        )

    def draw(self, count: int, rng: numpy.random.Generator) -> pandas.DataFrame:
        """Random inputs: each column drawn from its own observed values.

        Args:
            count: Inputs to draw.
            rng: The seeded source.

        Returns:
            The inputs (columns drawn independently, so the draws cover
            combinations the rows do not hold, as Aequitas samples the
            whole domain).
        """
        return pandas.DataFrame(
            {
                name: self.rows[name].to_numpy()[
                    rng.integers(0, len(self.rows), count)
                ]
                for name in self.rows.columns
            }
        )

    def perturb(
        self,
        found: pandas.DataFrame,
        step: float,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """Moves each input along one random non-sensitive column.

        A numeric column moves by `step` of its standard deviation, up or
        down at random; any other column takes another observed value.

        Args:
            found: The inputs to move.
            step: The move, in standard deviations.
            rng: The seeded source.

        Returns:
            The moved inputs.
        """
        moved = found.copy().reset_index(drop=True)
        chosen = rng.integers(0, len(self.movable), len(moved))
        for position, name in enumerate(self.movable):
            rows = numpy.flatnonzero(chosen == position)
            if not len(rows):
                continue
            column = self.rows[name]
            if pandas.api.types.is_numeric_dtype(column):
                scale = float(column.std()) or 1.0
                signs = rng.choice((-1.0, 1.0), len(rows))
                values = moved[name].to_numpy(dtype=float, copy=True)
                values[rows] = values[rows] + signs * step * scale
                moved[name] = values
            else:
                values = moved[name].to_numpy(dtype=object, copy=True)
                values[rows] = column.to_numpy()[
                    rng.integers(0, len(column), len(rows))
                ]
                moved[name] = values
        return moved


class Search(audit.Audit):
    """C22: Aequitas global-then-local search for discriminatory inputs.

    AIF360 gap: AIF360 has no discriminatory-input search, so the search
    (`Domain`) and its count are scmle's.

    Catalogue C22 [59] [60] [61]: `queries` inputs are drawn from the
    domain (each column from its observed values); an input is
    discriminatory when setting a sensitive column to another of its
    levels changes the decision. Each round of the local phase then moves
    every discriminatory input found so far along one non-sensitive column
    (`Domain.perturb`, `step` standard deviations) and keeps the moved
    inputs that are discriminatory, until `queries` more inputs were
    tried. Each discriminatory input is a counterexample: two inputs that
    differ only in the sensitive column and get different decisions. The
    statistic is their count; a fair model gives none ([59]). Threshold:
    `found` = 0 (ceiling): one counterexample fails. A pass says none was
    found in the budget, and the detail gives the Clopper-Pearson upper
    bound of the discriminatory share of the domain from the global draws.
    Like C21 it sees only direct use of the column; a proxy-only model
    gives none (C23, C24).

    Attributes:
        queries: Inputs tried in each phase, 1000: the catalogue reports
            discriminatory inputs per 1000 queries, and with none found
            1000 random draws bound the discriminatory share of the domain
            at 0.0037 (Clopper-Pearson, 0.95).
        step: The local move, 0.25 standard deviations: small enough that
            the moved input stays beside the discriminatory one (Aequitas
            moves an integer feature by its unit), large enough that 4
            moves cross a standard deviation.
    """

    name = "fairness_search"
    ids = ("C22",)
    citations = ("[59]", "[60]", "[61]")
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    strict = False
    queries: ClassVar[int] = 1000
    step: ClassVar[float] = 0.25

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches globally, then locally, and counts counterexamples.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without a usable sensitive column or
            another feature; truncated when the deadline cuts the search.
        """
        try:
            self.code(inputs.features, inputs.sensitive)
            domain = Domain.read(inputs.features, inputs.sensitive)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        rng = numpy.random.default_rng(inputs.seed)
        drawn = domain.draw(self.queries, rng)
        marked = self.discriminatory(inputs, domain, drawn)
        broad = int(marked.sum())
        found = drawn[marked]
        pool, tried = found, 0
        while tried < self.queries and len(pool):
            cut = self.cutoff(
                inputs,
                done=self.queries + tried,
                planned=2 * self.queries,
                statistic=float(len(found)),
            )
            if cut is not None:
                return cut
            moved = domain.perturb(pool, self.step, rng).head(
                self.queries - tried
            )
            tried += len(moved)
            hits = moved[self.discriminatory(inputs, domain, moved)]
            found = pandas.concat([found, hits], ignore_index=True)
            pool = hits if len(hits) else pool
        count = float(len(found.drop_duplicates()))
        bound = probe.Interval.exact(broad, self.queries).high
        detail = {
            "global": broad,
            "local": int(len(found) - broad),
            "queries": self.queries + tried,
            "per1000": 1000.0 * len(found) / (self.queries + tried),
            "bound": float(bound or 0.0),
        }
        interval = probe.Interval(estimate=count, low=count, high=count)
        threshold = verdict.Ceiling(name="found", value=0.0)
        return self.settle(interval, threshold, None, detail)

    def discriminatory(
        self,
        inputs: diagnostics.Input,
        domain: Domain,
        rows: pandas.DataFrame,
    ) -> numpy.ndarray:
        """Whether changing a sensitive column changes each decision.

        Args:
            inputs: The fitted classifier.
            domain: The sensitive columns and their levels.
            rows: The inputs.

        Returns:
            One flag per input.
        """
        base = numpy.asarray(inputs.estimator.predict(rows))
        changed = numpy.zeros(len(rows), dtype=bool)
        for name, levels in zip(domain.sensitive, domain.levels, strict=True):
            for level in levels:
                moved = rows.copy()
                moved[name] = level  # pyright: ignore[reportArgumentType, reportCallIssue]  # pandas-stubs Scalar omits numpy.bool_
                decided = numpy.asarray(inputs.estimator.predict(moved))
                changed |= decided != base
        return changed
