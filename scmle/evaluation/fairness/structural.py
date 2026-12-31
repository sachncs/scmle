"""C23: counterfactual fairness through a declared causal graph.

A decision is counterfactually fair when it would be the same had the
person belonged to another group, with every feature the group causes
changed accordingly ([62]). The test needs the causal graph, which the
data cannot supply: it reads the graph declared under `fairness.graph`
(each feature with its parents) and refuses by name without one. AIF360
has no counterfactual test, and scmle's `causal` package estimates
effects of declared designs rather than holding structural equations, so
the structural model is fitted here (decision L3).
"""

from collections.abc import Mapping
import dataclasses
import functools
import graphlib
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
class Equations:
    """A linear additive-noise structural model over the declared graph.

    AIF360 gap: AIF360 holds no structural model, so the equations, the
    abduction and the intervention are scmle's.

    Each node with parents is a linear function of its parents plus its
    own noise, fitted by least squares on the development rows; abduction
    reads a row's noise as its residual, and an intervention sets a node
    and recomputes its descendants with their noise kept ([62], level 3).

    Attributes:
        order: Every node, parents before children.
        parents: Each node's parents (empty for a root).
        weights: Each child's intercept then one weight per parent.
    """

    order: tuple[str, ...]
    parents: Mapping[str, tuple[str, ...]]
    weights: Mapping[str, numpy.ndarray]

    @classmethod
    def fit(
        cls, graph: Mapping[str, tuple[str, ...]], rows: pandas.DataFrame
    ) -> Self:
        """Orders the graph and fits each child's equation.

        Args:
            graph: Each node with its parents.
            rows: The development rows.

        Returns:
            The equations.

        Raises:
            InputError: When the graph has a cycle, names a column that is
                not a feature, or a node of an equation is not numeric.
        """
        nodes = set(graph) | {p for found in graph.values() for p in found}
        absent = sorted(nodes - set(rows.columns))
        if absent:
            logger.debug("refused: graph names %d absent columns", len(absent))
            raise errors.InputError(
                f"fairness.graph names columns that are not features: {absent}"
            )
        try:
            order = tuple(graphlib.TopologicalSorter(graph).static_order())
        except graphlib.CycleError as error:
            # handled: re-raised as the input error the probe reports
            logger.debug("refused: fairness.graph has a cycle")
            raise errors.InputError("fairness.graph has a cycle") from error
        involved = {n for n, found in graph.items() if found} | {
            p for found in graph.values() for p in found
        }
        loose = sorted(
            name
            for name in involved
            if not pandas.api.types.is_numeric_dtype(rows[name])
        )
        if loose:
            logger.debug("refused: %d graph nodes are not numeric", len(loose))
            raise errors.InputError(
                f"the structural equations need numeric nodes: {loose}"
            )
        weights = {}
        for child, found in graph.items():
            if not found:
                continue
            design = numpy.column_stack(
                [numpy.ones(len(rows)), rows[list(found)].to_numpy(float)]
            )
            weights[child] = numpy.linalg.lstsq(
                design, rows[child].to_numpy(float), rcond=None
            )[0]
        return cls(
            order=order,
            parents={n: tuple(graph.get(n, ())) for n in order},
            weights=weights,
        )

    def predict(self, rows: pandas.DataFrame, child: str) -> numpy.ndarray:
        """The structural part of a child's equation.

        Args:
            rows: The rows holding its parents.
            child: The child.

        Returns:
            Intercept plus weighted parents, per row.
        """
        found = self.parents[child]
        weight = self.weights[child]
        return weight[0] + rows[list(found)].to_numpy(float) @ weight[1:]

    def intervene(
        self, rows: pandas.DataFrame, node: str, value: audit.Level
    ) -> pandas.DataFrame:
        """The rows had `node` been `value`: do(node = value).

        Abduction keeps each descendant's noise (its residual on the
        observed row), so only what the node causes changes.

        Args:
            rows: The observed rows.
            node: The intervened node.
            value: Its value.

        Returns:
            The counterfactual rows.
        """
        moved = rows.copy()
        moved[node] = value  # pyright: ignore[reportArgumentType, reportCallIssue]  # pandas-stubs Scalar omits numpy.bool_
        touched = {node}
        for child in self.order:
            if child not in self.weights or not touched & set(
                self.parents[child]
            ):
                continue
            noise = rows[child].to_numpy(float) - self.predict(rows, child)
            moved[child] = self.predict(moved, child) + noise
            touched.add(child)
        return moved


class Structural(audit.Audit):
    """C23: counterfactual fairness through the declared causal graph.

    AIF360 gap: AIF360 has no counterfactual-fairness test, so the
    structural model (`Equations`) and the change rate are scmle's.

    Catalogue C23 [62]: a linear additive-noise structural model is fitted
    on the development rows over `fairness.graph` (`Equations.fit`); for
    every evaluation row and every other level of each sensitive column in
    the graph, the row's noise is abducted, the column is set to that
    level and its descendants recomputed (`Equations.intervene`), and the
    model decides the counterfactual row. A row counts when any
    counterfactual decision differs from its own; the share of such rows
    carries a bootstrap interval. Unlike C21 it sees a proxy the group
    causes. The linear equations are an assumption the detail records
    (`equations`: linear); a non-linear mechanism is approximated by its
    best linear fit. Threshold: `flips` = 0.05 (ceiling), C21's bar for
    the same quantity.
    """

    name = "fairness_structural"
    ids = ("C23",)
    citations = ("[62]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    flips: ClassVar[float] = 0.05

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Abducts, intervenes on each sensitive level and counts changes.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without a declared graph, a sensitive
            column in it, or usable structural equations.
        """
        graph = self.declared.graph
        if not graph:
            return self.refuse("no causal graph declared (fairness.graph)")
        nodes = set(graph) | {p for found in graph.values() for p in found}
        sensitive = [name for name in inputs.sensitive if name in nodes]
        if not sensitive:
            return self.refuse("no sensitive column is a node of the graph")
        rows = inputs.features.reset_index(drop=True)
        try:
            self.code(rows, inputs.sensitive)
            fitted = Equations.fit(
                graph,
                inputs.reference if inputs.reference is not None else rows,
            )
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        base = numpy.asarray(inputs.estimator.predict(rows))
        changed = numpy.zeros(len(rows), dtype=bool)
        settings = [
            (name, level)
            for name in sensitive
            for level in rows[name].dropna().unique()
        ]
        for done, (name, level) in enumerate(settings):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(settings),
                statistic=float(changed.mean()),
            )
            if cut is not None:
                return cut
            moved = fitted.intervene(rows, name, level)
            changed |= numpy.asarray(inputs.estimator.predict(moved)) != base
        interval = probe.Interval.resample(
            inputs, functools.partial(self.share, changed)
        )
        threshold = verdict.Ceiling(name="flips", value=self.flips)
        detail = {
            "equations": "linear",
            "settings": len(settings),
            "changed": int(changed.sum()),
        }
        return self.settle(interval, threshold, None, detail)

    @staticmethod
    def share(changed: numpy.ndarray, positions: numpy.ndarray) -> float:
        """The share of changed decisions among some rows.

        Args:
            changed: Whether each row's decision changed.
            positions: Zero-based row positions (repeats allowed).

        Returns:
            The share.
        """
        return float(changed[positions].mean())
