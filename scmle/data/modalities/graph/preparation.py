"""Leakage-safe node splits and bounded numeric node features."""

from datetime import datetime
import logging
import math

import numpy

from scmle.contracts import errors
from scmle.data.modalities.graph.elements import Edge
from scmle.data.modalities.graph.elements import TemporalError
from scmle.data.modalities.graph.evidence import Features
from scmle.data.modalities.graph.evidence import Partition
from scmle.data.modalities.graph.structure import Structure

logger = logging.getLogger(__name__)


class Quota(Structure):
    """How a node split's fractions are checked and turned into counts.

    A base without fields, so `Preparation` keeps the slots of `Structure`.
    """

    __slots__ = ()

    @staticmethod
    def screen(fractions: tuple[float, float, float]) -> None:
        """Checks that split fractions are finite, non-negative, sum to one.

        Args:
            fractions: The train, validation and test shares.

        Raises:
            InputError: If a fraction is negative or not finite, or the
                fractions do not sum to one.
        """
        if any(value < 0 or not math.isfinite(value) for value in fractions):
            logger.debug("split fractions are negative or not finite")
            raise errors.InputError(
                "split fractions must be finite and non-negative"
            )
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
            logger.debug("split fractions sum to %s, not one", sum(fractions))
            raise errors.InputError("split fractions must sum to one")

    @staticmethod
    def apportion(
        fractions: tuple[float, float, float], count: int
    ) -> list[int]:
        """Divides nodes among the partitions by largest remainder.

        Args:
            fractions: Train, validation and test shares, summing to one.
            count: Number of nodes to divide.

        Returns:
            The node count of each partition. When there are enough nodes,
            every partition with a positive share gets at least one; otherwise
            the partitions with the largest shares get one each.
        """
        positive = [index for index, value in enumerate(fractions) if value]
        counts = [0, 0, 0]
        if count >= len(positive):
            raw = [count * value for value in fractions]
            floors = [int(value) for value in raw]
            counts = list(floors)
            remainder = count - sum(floors)
            order = sorted(
                range(len(fractions)),
                key=lambda index: (
                    raw[index] - floors[index],
                    fractions[index],
                    -index,
                ),
                reverse=True,
            )
            for index in order[:remainder]:
                counts[index] += 1
            empty = sorted(
                (index for index in positive if not counts[index]),
                key=lambda index: (fractions[index], -index),
                reverse=True,
            )
            for index in empty:
                donor = max(
                    range(len(fractions)),
                    key=lambda other: (counts[other], fractions[other], -other),
                )
                counts[donor] -= 1
                counts[index] = 1
        else:
            order = sorted(
                range(len(fractions)),
                key=lambda index: (fractions[index], -index),
                reverse=True,
            )
            for index in order[:count]:
                counts[index] = 1
        return counts


class Preparation(Quota):
    """Leakage-safe node splits and bounded numeric features of a graph."""

    __slots__ = ()

    def debut(self) -> dict[str, datetime]:
        """The time each node is first seen: its earliest timed edge.

        Returns:
            For each node with at least one timed edge, the earliest event time
            of its edges; nodes without one are absent.
        """
        seen: dict[str, datetime] = {}
        for edge in self.edges:
            if edge.time is None:
                continue
            for node in (edge.source, edge.target):
                if node not in seen or edge.time < seen[node]:
                    seen[node] = edge.time
        return seen

    def chronicle(self) -> list[str]:
        """Orders the nodes of a timed graph by when they are first seen.

        Every edge of the graph must carry an event time.

        Returns:
            The node ids, earliest first seen first; ties by id.

        Raises:
            TemporalError: If only some edges are timed (the order of the
                others is unknown), or a node has no edge to be seen by.
        """
        timed = sum(edge.time is not None for edge in self.edges)
        if timed != len(self.edges):
            logger.debug(
                "graph is partly timed: %d of %d edges", timed, len(self.edges)
            )
            raise TemporalError(
                f"graph is partly timed ({timed} of {len(self.edges)} edges): "
                "a node split cannot order its nodes in time"
            )
        seen = self.debut()
        unseen = sorted(set(self.identifiers) - set(seen))
        if unseen:
            logger.debug("%d graph nodes have no timed edge", len(unseen))
            raise TemporalError(
                f"{len(unseen)} node(s) have no timed edge, so when they are "
                f"first seen is unknown: {unseen[:5]}"
            )
        return sorted(self.identifiers, key=lambda node: (seen[node], node))

    def arrange(self, seed: int) -> numpy.ndarray:
        """The order `induct` deals the nodes out in.

        Args:
            seed: Seed of the shuffle of an untimed graph.

        Returns:
            A timed graph's nodes earliest first seen first (`chronicle`), else
            the nodes shuffled with the seed.
        """
        if any(edge.time is not None for edge in self.edges):
            return numpy.asarray(self.chronicle(), dtype=object)
        identifiers = numpy.asarray(self.identifiers, dtype=object)
        generator = numpy.random.default_rng(seed)
        return identifiers[generator.permutation(len(identifiers))]

    def induct(
        self,
        train: float = 0.8,
        validation: float = 0.1,
        test: float = 0.1,
        seed: int = 0,
    ) -> Partition:
        """Creates deterministic node partitions with no retained edge leakage.

        An untimed graph's nodes are shuffled with the seed; a timed graph's
        nodes are ordered by when they are first seen (`chronicle`), so the
        validation and test nodes are the latest and no node is trained on that
        appears after a held-out one (MM-11). The nodes are divided by the
        fractions; every partition with a positive fraction receives at least
        one node when there are enough nodes. Edges inside a partition are
        retained for it and edges between partitions are withheld.

        The graph must be valid.

        Args:
            train: Share of nodes for training.
            validation: Share of nodes for validation.
            test: Share of nodes for testing.
            seed: Seed of the node shuffle of an untimed graph.

        Returns:
            The node and edge partitions with the seed.

        Raises:
            ValueError: If a fraction is negative or not finite, or the
                fractions do not sum to one. An invalid graph raises
                ValidationError from `ensure`; a partly timed graph raises
                TemporalError from `chronicle`.
        """
        self.ensure()
        fractions = (train, validation, test)
        self.screen(fractions)
        shuffled = self.arrange(seed)
        counts = self.apportion(fractions, len(shuffled))
        first = counts[0]
        second = first + counts[1]
        groups = (
            tuple(sorted(str(value) for value in shuffled[:first])),
            tuple(sorted(str(value) for value in shuffled[first:second])),
            tuple(sorted(str(value) for value in shuffled[second:])),
        )
        partitions = {
            identifier: index
            for index, nodes in enumerate(groups)
            for identifier in nodes
        }
        retained: list[list[Edge]] = [[], [], []]
        withheld: list[Edge] = []
        for edge in self.edges:
            source = partitions[edge.source]
            if source == partitions[edge.target]:
                retained[source].append(edge)
            else:
                withheld.append(edge)
        logger.info(
            "split %d graph nodes into %d, %d and %d with %d edges withheld",
            len(shuffled),
            len(groups[0]),
            len(groups[1]),
            len(groups[2]),
            len(withheld),
        )
        return Partition(
            train_nodes=groups[0],
            validation_nodes=groups[1],
            test_nodes=groups[2],
            train_edges=tuple(retained[0]),
            validation_edges=tuple(retained[1]),
            test_edges=tuple(retained[2]),
            withheld=tuple(withheld),
            seed=seed,
        )

    def valence(self) -> dict[str, list[float]]:
        """Computes the out-degree, in-degree and weighted degree of each node.

        Returns:
            For each node id, the three degrees in that order; the weighted
            degree is the summed weight of incident edges. Edges with an
            endpoint outside the node set are not counted at that endpoint.
        """
        degrees = {
            identifier: [0.0, 0.0, 0.0] for identifier in self.identifiers
        }
        for edge in self.edges:
            if edge.source in degrees:
                degrees[edge.source][0] += 1.0
                degrees[edge.source][2] += edge.weight
            if edge.target in degrees:
                degrees[edge.target][1] += 1.0
                degrees[edge.target][2] += edge.weight
        return degrees

    @staticmethod
    def featurize(
        rows: list[list[float]], width: int, *, standardize: bool
    ) -> tuple[tuple[float, ...], ...]:
        """Turns feature rows into the immutable values of a feature matrix.

        Args:
            rows: One list of features per node, already cut to ``width``.
            width: Number of columns kept.
            standardize: Whether to scale each column to zero mean and unit
                variance (constant columns are only centred).

        Returns:
            The values as nested tuples; empty rows when there is no row or no
            column.

        Raises:
            ValueError: If a feature value is not finite.
        """
        if not (rows and width):
            return ((),) * len(rows)
        matrix = numpy.asarray(rows, dtype=numpy.float64)
        if not numpy.isfinite(matrix).all():
            logger.debug("prepared graph features are not finite")
            raise errors.InputError("prepared features must be finite")
        if standardize:
            means = matrix.mean(axis=0)
            scales = matrix.std(axis=0)
            scales[scales == 0] = 1.0
            matrix = (matrix - means) / scales
        return tuple(tuple(float(value) for value in row) for row in matrix)

    def prepare(
        self,
        nodes: int = 100_000,
        columns: int = 512,
        standardize: bool = False,
        structural: bool = True,
    ) -> Features:
        """Prepares bounded numeric node features for a baseline model.

        User-provided features are followed by deterministic degree features
        when ``structural`` is true. Nodes and features are truncated in
        canonical order, and no graph-neural-network dependency is introduced.
        Structural features are out-degree, in-degree and weighted degree (the
        summed weight of incident edges).

        The graph must be valid.

        Args:
            nodes: Largest number of nodes kept, in canonical order.
            columns: Largest number of columns kept.
            standardize: Whether to scale each column to zero mean and unit
                variance (constant columns are only centred).
            structural: Whether to append the degree features.

        Returns:
            The prepared features. Without any column the rows are empty.

        Raises:
            ValueError: If ``nodes`` or ``columns`` is below one, or a
                feature value is not finite. An invalid graph raises
                ValidationError from `ensure`.
        """
        self.ensure()
        if nodes < 1 or columns < 1:
            logger.debug("graph feature limits are below one")
            raise errors.InputError("nodes and columns must be at least one")
        kept = self.nodes[:nodes]
        dimension = max((len(node.features) for node in kept), default=0)
        names = list(self.features)
        if dimension and not names:
            names = [f"feature_{index}" for index in range(dimension)]
        rows = [list(node.features) for node in kept]
        if structural:
            degrees = self.valence()
            for index, node in enumerate(kept):
                rows[index].extend(degrees[node.identifier])
            names.extend(("out_degree", "in_degree", "weighted_degree"))
        width = min(columns, max((len(row) for row in rows), default=0))
        rows = [row[:width] for row in rows]
        names = names[:width]
        logger.debug(
            "prepared %d graph nodes with %d columns", len(kept), width
        )
        return Features(
            identifiers=tuple(node.identifier for node in kept),
            names=tuple(names),
            values=self.featurize(rows, width, standardize=standardize),
            standardized=standardize,
        )
