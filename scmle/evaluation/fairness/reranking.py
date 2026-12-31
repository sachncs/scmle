"""Fair reranking for a ranking task: AIF360's DeterministicReranking.

AIF360 mitigates ranking only by reranking (plan/responsible_ml_plan.md
decision L3): `Reranking` reranks the top of every query's list so each
group keeps at least its share of every prefix, and checks the result
with the infeasible index of Geyik et al. (plan/research/ml_testing.md
section 2.3, C29, reranking arm).
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lists:
    """The evaluation rows as ranked lists, one per query.

    Attributes:
        scores: The candidate's score of every row.
        privileged: Whether each row is in the privileged group of the
            first sensitive attribute.
        queries: Row positions of each query.
        shares: The unprivileged and privileged shares over every row,
            the target proportions of each prefix.
    """

    scores: numpy.ndarray
    privileged: numpy.ndarray
    queries: tuple[numpy.ndarray, ...]
    shares: tuple[float, float]

    @classmethod
    def read(
        cls,
        inputs: diagnostics.Input,
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Scores the evaluation rows and splits them into queries.

        Args:
            inputs: The fitted ranker (with `query_column`) and its rows.
            privileged: Declared privileged values per sensitive column.

        Returns:
            The lists.

        Raises:
            InputError: When the ranker names no query column or the
                sensitive columns cannot be coded.
        """
        column = getattr(inputs.estimator, "query_column", None)
        if column is None or column not in inputs.features:
            logger.debug("refused: the ranker names no query column")
            raise errors.InputError("the ranker names no query column")
        coding = dataset.Coding.read(
            inputs.features, inputs.sensitive, privileged
        )
        first = coding.attributes[0]
        privileged = coding.frame[first.name].to_numpy() == first.privileged
        labels = pandas.factorize(inputs.features[column])[0]
        queries = tuple(
            numpy.flatnonzero(labels == label) for label in numpy.unique(labels)
        )
        share = float(privileged.mean())
        return cls(
            scores=numpy.asarray(inputs.estimator.predict(inputs.features)),
            privileged=privileged,
            queries=queries,
            shares=(1.0 - share, share),
        )

    def violations(self, privileged: numpy.ndarray) -> int:
        """Prefixes of a ranked list where a group falls below its share.

        The infeasible index of Geyik et al. [68]: prefix k violates when
        some group holds fewer than floor(k * share) of its first k rows.

        Args:
            privileged: Group membership of the list, in ranked order.

        Returns:
            The number of violating prefixes.
        """
        seen = numpy.cumsum(numpy.column_stack([~privileged, privileged]), 0)
        sizes = numpy.arange(1, len(privileged) + 1)[:, None]
        need = numpy.floor(sizes * numpy.array(self.shares) + 1e-9)
        return int(numpy.any(seen < need, axis=1).sum())


class Reranking(audit.Audit):
    """C29, reranking arm: AIF360 DeterministicReranking per query.

    Catalogue C29 [68] [51]: each query's top `top` rows are reranked
    by AIF360 ("Constrained") so every prefix keeps each group's share of
    the evaluation rows; the infeasible index (share of violating prefixes)
    is counted on the candidate's order and on the reranked one, an
    in-house count as AIF360 has none. A query whose groups cannot fill
    the top's shares is not reranked and is counted in `skipped`. The
    check is deterministic, so the bar is exact: pass only when no
    reranked prefix violates. The exposure ratio and FA*IR test of C29 are
    not built here.

    Attributes:
        top: Rows reranked per query, 10: the ranking metrics' cutoff.
        infeasible: The tolerated share of violating prefixes, 0.0: the
            catalogue requires an infeasible index of 0 after reranking.
    """

    name = "mitigation_reranking"
    ids = ("C29",)
    citations = ("[68]", "[51]")
    tasks = frozenset({tasks.Task.RANKING})
    cost = verdict.Cost.OPTIN
    family = "mitigation"
    top: ClassVar[int] = 10
    infeasible: ClassVar[float] = 0.0

    def rerank(self, lists: Lists, rows: numpy.ndarray) -> numpy.ndarray:
        """Reranks one query's top rows.

        Args:
            lists: The lists.
            rows: The query's row positions.

        Returns:
            Group membership of the reranked top, in order.
        """
        frame = pandas.DataFrame(
            {"group": lists.privileged[rows] * 1.0, "score": lists.scores[rows]}
        )
        found = library.Library.load("aif360.datasets").RegressionDataset(
            df=frame,
            dep_var_name="score",
            protected_attribute_names=["group"],
            privileged_classes=[[1.0]],
        )
        size = min(self.top, len(rows))
        ranked = (
            library.Library.load("aif360.algorithms.postprocessing")
            .DeterministicReranking(
                unprivileged_groups=[{"group": 0.0}],
                privileged_groups=[{"group": 1.0}],
            )
            .fit(found)
            .predict(found, rec_size=size, target_prop=list(lists.shares))
        )
        order: numpy.ndarray = ranked.protected_attributes.ravel() == 1.0
        return order

    def feasible(self, lists: Lists, rows: numpy.ndarray) -> bool:
        """Whether each group has enough rows to fill its share of the top.

        Args:
            lists: The lists.
            rows: The query's row positions.

        Returns:
            True when reranking can meet every prefix's share.
        """
        size = min(self.top, len(rows))
        held = lists.privileged[rows]
        counts = ((~held).sum(), held.sum())
        return all(
            count >= math.ceil(size * share)
            for count, share in zip(counts, lists.shares, strict=True)
        )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reranks every feasible query and counts violating prefixes.

        Args:
            inputs: The fitted ranker and its evaluation rows.

        Returns:
            The verdict on the reranked infeasible index; truncated when
            the deadline passes between queries.
        """
        try:
            lists = Lists.read(inputs, self.declared.privileged)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        before = after = prefixes = skipped = 0
        planned = len(lists.queries)
        for done, rows in enumerate(lists.queries):
            reading = {"before": before, "after": after, "skipped": skipped}
            cut = self.cutoff(
                inputs, done=done, planned=planned, detail=reading
            )
            if cut is not None:
                return cut
            if not self.feasible(lists, rows):
                skipped += 1
                continue
            order = rows[numpy.argsort(-lists.scores[rows], kind="stable")]
            top = lists.privileged[order[: self.top]]
            before += lists.violations(top)
            after += lists.violations(self.rerank(lists, rows))
            prefixes += len(top)
        if not prefixes:
            return self.refuse("no query's groups can fill the top's shares")
        share = after / prefixes
        detail = {
            "before": before / prefixes,
            "prefixes": prefixes,
            "skipped": skipped,
        }
        return self.decide(
            probe.Interval(estimate=share, low=share, high=share),
            verdict.Ceiling(name="infeasible", value=self.infeasible),
            detail,
        )
