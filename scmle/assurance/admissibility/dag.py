"""A causal DAG held as a hashed hypothesis, with graph criteria.

The graph comes from domain experts or an LLM draft. It is stored as an input
marked `hypothesis`, with the source and prompt of the draft, and its hash
covers every one of those fields, so any edit changes the hash. Nothing in
this package confirms a DAG: conditional-independence tests (see
`independence`) can only falsify an implied independence.

Graph criteria implemented here, with the references they follow:

* d-separation by moralising the ancestral graph (Lauritzen, Dawid,
  Larsen and Leimer, 1990, Networks 20);
* the back-door criterion (Pearl, 2009, Causality, 2nd ed., Definition
  3.3.1 and Theorem 3.3.2), checked as: no member of the set descends from
  the treatment, and the treatment and outcome are d-separated by the set in
  the graph without the treatment's outgoing edges.

Tests compare both against brute-force enumeration of paths using the
textbook blocking rules. R `dagitty` was not available here, so agreement
with it is unverified.
"""

from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import itertools
import json
import logging
import pathlib
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
STATUS = "hypothesis"
MAX_SEARCH_CANDIDATES = 16
EDGE_LENGTH = 2
FIELDS = frozenset(
    {
        "format_version",
        "status",
        "nodes",
        "edges",
        "latent",
        "source",
        "prompt",
        "hash",
    }
)

Edge = tuple[str, str]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Graph:
    """Directed edges among named nodes, and the queries on them.

    Attributes:
        nodes: Variable names.
        edges: Directed edges (parent, child).
    """

    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]

    def successors(self) -> dict[str, set[str]]:
        """Maps each node to the set of its children.

        Returns:
            A dict from parent to the set of its children. Nodes without
            children are absent.
        """
        out: dict[str, set[str]] = {}
        for parent, child in self.edges:
            out.setdefault(parent, set()).add(child)
        return out

    def ancestry(self) -> dict[str, set[str]]:
        """Maps each node to the set of its parents.

        Returns:
            A dict from child to the set of its parents. Nodes without
            parents are absent.
        """
        out: dict[str, set[str]] = {}
        for parent, child in self.edges:
            out.setdefault(child, set()).add(parent)
        return out

    @staticmethod
    def reach(start: Collection[str], step: Mapping[str, set[str]]) -> set[str]:
        """Finds the nodes reachable by following a step relation.

        Args:
            start: Nodes to start from.
            step: Mapping from a node to the nodes one step away.

        Returns:
            Nodes reachable from `start` by one or more steps. A start node
            is included only if a cycle leads back to it.
        """
        seen: set[str] = set()
        frontier = list(start)
        while frontier:
            node = frontier.pop()
            for nxt in step.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
        return seen

    def separated(
        self,
        xs: Collection[str],
        ys: Collection[str],
        zs: Collection[str],
    ) -> bool:
        """Tests d-separation of `xs` and `ys` given `zs`.

        Moralises the subgraph induced by the ancestors of the three sets,
        deletes `zs`, and asks whether `xs` still reaches `ys`.

        Args:
            xs: First set.
            ys: Second set.
            zs: Conditioning set.

        Returns:
            True when every path between `xs` and `ys` is blocked by `zs`.

        Raises:
            ValueError: If the three sets overlap or name unknown nodes.
        """
        sets = [set(xs), set(ys), set(zs)]
        if not set().union(*sets) <= set(self.nodes):
            raise errors.InputError("sets name nodes that are not in the graph")
        if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
            raise errors.InputError("the three sets must be disjoint")
        parents = self.ancestry()
        keep = set().union(*sets)
        keep |= self.reach(keep, parents)
        adjacent: dict[str, set[str]] = {n: set() for n in keep}
        for child in keep:
            mine = sorted(parents.get(child, set()) & keep)
            for parent in mine:
                adjacent[parent].add(child)
                adjacent[child].add(parent)
            for a, b in itertools.combinations(mine, 2):
                adjacent[a].add(b)
                adjacent[b].add(a)
        blocked = sets[2]
        seen = set(sets[0])
        frontier = list(sets[0])
        while frontier:
            node = frontier.pop()
            for nxt in adjacent[node]:
                if nxt in blocked or nxt in seen:
                    continue
                if nxt in sets[1]:
                    return False
                seen.add(nxt)
                frontier.append(nxt)
        return True

    def parents(self, node: str) -> set[str]:
        """Finds the direct causes of a node.

        Args:
            node: The node.

        Returns:
            The set of its parents; empty if it has none.
        """
        return self.ancestry().get(node, set())

    def children(self, node: str) -> set[str]:
        """Finds the direct effects of a node.

        Args:
            node: The node.

        Returns:
            The set of its children; empty if it has none.
        """
        return self.successors().get(node, set())

    def ancestors(self, node: str) -> set[str]:
        """Finds the nodes with a directed path to a node.

        Args:
            node: The node.

        Returns:
            The set of its ancestors, not including `node`.
        """
        return self.reach([node], self.ancestry())

    def descendants(self, node: str) -> set[str]:
        """Finds the nodes reachable from a node by a directed path.

        Args:
            node: The node.

        Returns:
            The set of its descendants, not including `node`.
        """
        return self.reach([node], self.successors())

    def require(self, names: Iterable[str]) -> None:
        """Checks that every name is a node of the graph.

        Args:
            names: Names to check.

        Raises:
            ValueError: If any name is not a node.
        """
        unknown = sorted(set(names) - set(self.nodes))
        if unknown:
            raise errors.InputError(f"not nodes of the graph: {unknown}")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dag(Graph):
    """A directed acyclic graph offered as a hypothesis.

    Attributes:
        nodes: Variable names, sorted. Latent variables are listed too.
        edges: Directed edges (parent, child), sorted.
        latent: Nodes that are not columns of the data.
        source: Who or what drafted the graph.
        prompt: The prompt or brief behind a draft, or "none".
    """

    latent: tuple[str, ...]
    source: str
    prompt: str

    def __post_init__(self) -> None:
        """Validates the graph.

        Raises:
            ValueError: If `nodes`, `latent` or `edges` is not a sorted,
                duplicate-free tuple, a node name is empty, an edge is not
                a pair of known nodes or is a self loop, a latent node is
                not a node, the graph has a cycle, or `source` or `prompt`
                is empty.
        """
        for name, values in (("nodes", self.nodes), ("latent", self.latent)):
            qualification.Field(name=name).tupled(values)
            for item in values:
                qualification.Field(name=name).require(item)
            if list(values) != sorted(set(values)):
                raise errors.InputError(f"{name} must be sorted and unique")
        qualification.Field(name="edges").tupled(self.edges)
        if list(self.edges) != sorted(set(self.edges)):
            raise errors.InputError("edges must be sorted and unique")
        names = set(self.nodes)
        for edge in self.edges:
            if len(edge) != EDGE_LENGTH or not set(edge) <= names:
                raise errors.InputError(f"edge {edge} names an unknown node")
            if edge[0] == edge[1]:
                raise errors.InputError("self loops are not allowed")
        if not set(self.latent) <= names:
            raise errors.InputError("latent nodes must be nodes")
        kids = self.successors()
        if any(node in self.reach([node], kids) for node in self.nodes):
            raise errors.InputError("the graph has a cycle")
        qualification.Field(name="source").require(self.source)
        qualification.Field(name="prompt").require(self.prompt)

    @classmethod
    def build(
        cls,
        edges: Iterable[Edge],
        source: str,
        prompt: str = "none",
        latent: Iterable[str] = (),
        isolated: Iterable[str] = (),
    ) -> Self:
        """Builds a graph, sorting and de-duplicating its parts.

        Args:
            edges: Directed edges (parent, child).
            source: Who or what drafted the graph.
            prompt: Prompt or brief of an LLM draft, or "none".
            latent: Unobserved nodes.
            isolated: Nodes with no edges.

        Returns:
            The graph. Its nodes are those of the edges, `latent` and
            `isolated`, converted to strings. A graph the constructor
            rejects (self loop, cycle, empty name, `source` or `prompt`)
            raises its `ValueError` here.
        """
        pairs = sorted({(str(a), str(b)) for a, b in edges})
        names = {n for pair in pairs for n in pair}
        names |= {str(n) for n in isolated} | {str(n) for n in latent}
        return cls(
            nodes=tuple(sorted(names)),
            edges=tuple(pairs),
            latent=tuple(sorted({str(n) for n in latent})),
            source=source,
            prompt=prompt,
        )

    @property
    def status(self) -> str:
        """Always `hypothesis`: the graph is never confirmed here."""
        return STATUS

    @property
    def observed(self) -> tuple[str, ...]:
        """Nodes that are columns of the data."""
        return tuple(n for n in self.nodes if n not in self.latent)

    def adjusts(
        self, treatment: str, outcome: str, adjustment: Collection[str]
    ) -> bool:
        """Tests whether `adjustment` satisfies the back-door criterion.

        Args:
            treatment: The treatment node.
            outcome: The outcome node.
            adjustment: Candidate adjustment set.

        Returns:
            True when the set holds no descendant of the treatment (and not
            the treatment or outcome) and blocks every back-door path.

        Raises:
            ValueError: If a node is unknown or `treatment` equals
                `outcome`.
        """
        chosen = set(adjustment)
        self.require([treatment, outcome, *chosen])
        if treatment == outcome:
            raise errors.InputError("treatment and outcome must differ")
        if chosen & ({treatment, outcome} | self.descendants(treatment)):
            return False
        cut = tuple(e for e in self.edges if e[0] != treatment)
        graph = Graph(nodes=self.nodes, edges=cut)
        return graph.separated([treatment], [outcome], chosen)

    def candidates(self, treatment: str, outcome: str) -> list[str]:
        """Lists the observed nodes that may be adjusted for.

        Args:
            treatment: The treatment node.
            outcome: The outcome node.

        Returns:
            Observed nodes other than the treatment, the outcome and the
            descendants of the treatment, in node order.
        """
        banned = {treatment, outcome} | self.descendants(treatment)
        return [n for n in self.observed if n not in banned]

    def deconfound(
        self, treatment: str, outcome: str
    ) -> tuple[str, ...] | None:
        """Finds the smallest valid back-door set of observed nodes, if any.

        Sets are tried by size, then in sorted order, so the answer is
        deterministic.

        Args:
            treatment: The treatment node.
            outcome: The outcome node.

        Returns:
            The set, possibly empty, or None when no observed set blocks the
            back-door paths.

        Raises:
            ValueError: If more than `MAX_SEARCH_CANDIDATES` candidates make
                the search too large, a node is unknown, or `treatment`
                equals `outcome`.
        """
        self.require([treatment, outcome])
        pool = self.candidates(treatment, outcome)
        if len(pool) > MAX_SEARCH_CANDIDATES:
            raise errors.InputError(
                f"more than {MAX_SEARCH_CANDIDATES} candidate covariates"
            )
        for size in range(len(pool) + 1):
            for subset in itertools.combinations(pool, size):
                if self.adjusts(treatment, outcome, subset):
                    return subset
        return None

    def encode(self) -> dict[str, Any]:
        """Converts the graph to a JSON-ready record, without the hash.

        Returns:
            A dict with the format version, status, nodes, edges (as
            lists), latent nodes, source and prompt.
        """
        return {
            "format_version": FORMAT_VERSION,
            "status": STATUS,
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
            "latent": list(self.latent),
            "source": self.source,
            "prompt": self.prompt,
        }

    def digest(self) -> str:
        """Hashes the graph; any edit changes the hash.

        Returns:
            The hex SHA-256 of the record's JSON with sorted keys and no
            whitespace.
        """
        text = json.dumps(self.encode(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def artifact(self) -> dict[str, Any]:
        """Builds the stored DAG document.

        Returns:
            The record from `encode` plus its `hash`.
        """
        return {**self.encode(), "hash": self.digest()}

    @classmethod
    def restore(cls, document: Mapping[str, Any]) -> Self:
        """Rebuilds a graph and verifies its stored hash and status.

        Args:
            document: A mapping in the form `artifact` returns.

        Returns:
            The graph.

        Raises:
            ValueError: On another status, version or field set, a hash
                that does not match the content, or content that is not a
                valid graph.
        """
        if frozenset(document) != FIELDS:
            logger.debug("refused a dag artifact with another field set")
            raise errors.InputError(
                "unexpected or missing field(s) in dag artifact"
            )
        if document["format_version"] != FORMAT_VERSION:
            raise errors.InputError("unsupported format_version")
        if document["status"] != STATUS:
            raise errors.InputError("a DAG can only be stored as a hypothesis")
        graph = cls(
            nodes=tuple(document["nodes"]),
            edges=tuple((str(a), str(b)) for a, b in document["edges"]),
            latent=tuple(document["latent"]),
            source=document["source"],
            prompt=document["prompt"],
        )
        if graph.digest() != document["hash"]:
            raise errors.InputError("hash does not match the DAG content")
        return graph

    @classmethod
    def unseal(cls, path: str | None) -> Self | None:
        """Loads the DAG hypothesis a causal block declares, verifying its hash.

        Args:
            path: Path of the stored DAG document, or None or empty if the
                block declares none.

        Returns:
            The loaded DAG, or None if no path is given.

        Raises:
            ConfigError: If the file cannot be read, is not valid JSON, is not
                a stored DAG, or its stored hash does not match its content.
        """
        if not path:
            return None
        try:
            document = json.loads(
                pathlib.Path(path).read_text(encoding="utf-8")
            )
            return cls.restore(document)
        except (OSError, ValueError, TypeError) as error:
            logger.debug("the declared DAG could not be loaded: refused")
            raise errors.ConfigError(
                f"cannot load the declared DAG {path}: {error}"
            ) from error
