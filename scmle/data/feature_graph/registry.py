"""Graph validation and node partitioning over the operation registry."""

import dataclasses
import logging

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.feature_graph.operations import Operation

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Graph:
    """A run of graph nodes, checked and split through the registry.

    Attributes:
        nodes: The nodes, in dependency order.
    """

    nodes: tuple[tasks.Node, ...]

    def segregate(self) -> tuple[list[tasks.Node], list[tasks.Node]]:
        """Separates ordered (series) nodes from row-wise nodes.

        Returns:
            The ordered nodes and the row-wise nodes, each in graph order. An
            unknown operation name propagates `Operation.lookup`'s
            `ConfigError`.
        """
        ordered = [n for n in self.nodes if Operation.lookup(n.op).ordered]
        rowwise = [n for n in self.nodes if not Operation.lookup(n.op).ordered]
        return ordered, rowwise

    def validate(self, available: set[str], data: tasks.Dataset) -> None:
        """Validates the nodes against the dataset's columns and the data spec.

        Args:
            available: Raw column names in the dataset.
            data: Column roles (target, group, time).

        Raises:
            ConfigError: For unknown operations, bad arity or parameters,
                missing inputs, use of the target, a node name that clashes
                with a raw column, ordered operations without a time column,
                or ordered nodes consuming row-wise ones.
        """
        known = set(available)
        rowwise: set[str] = set()
        for node in self.nodes:
            op = Operation.lookup(node.op)
            op.validate(node)
            if node.name in available:
                logger.debug("refused a node that clashes with a column")
                raise errors.ConfigError(
                    f"node '{node.name}' clashes with an existing column"
                )
            if data.target in node.inputs:
                logger.debug("refused a node reading the target")
                raise errors.ConfigError(
                    f"node '{node.name}' uses the target as an input (leakage)"
                )
            missing = [c for c in node.inputs if c not in known]
            if missing:
                logger.debug("refused a node reading unknown columns")
                raise errors.ConfigError(
                    f"node '{node.name}' uses unknown columns {missing}"
                )
            if op.ordered:
                if not data.time:
                    logger.debug("refused %s without a time column", node.op)
                    raise errors.ConfigError(
                        f"node '{node.name}': {node.op} needs data.time"
                    )
                if set(node.inputs) & rowwise:
                    logger.debug("refused an ordered node on row-wise nodes")
                    raise errors.ConfigError(
                        f"ordered node '{node.name}' cannot consume row-wise "
                        "nodes"
                    )
            else:
                rowwise.add(node.name)
            known.add(node.name)
        logger.debug("validated %d feature graph nodes", len(self.nodes))

    def roots(self, derived: set[str]) -> list[str]:
        """Lists the raw columns the nodes read.

        Args:
            derived: Names of columns produced by the graph, which are skipped.

        Returns:
            The distinct input columns not in `derived`, in first-use order.
        """
        needed: list[str] = []
        for node in self.nodes:
            for column in node.inputs:
                if column not in derived and column not in needed:
                    needed.append(column)
        return needed
