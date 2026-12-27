"""Near-duplicate grouping of image samples."""

from collections.abc import Mapping
import logging

from scmle.contracts import errors
from scmle.data.modalities.image.sample import Sample

logger = logging.getLogger(__name__)


class Duplicates:
    """Near-duplicate review of an image collection.

    Attributes:
        samples: The samples, in caller order.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]

    def group(
        self,
        limit: int = 1024,
        side: int = 8,
        distance: int = 8,
    ) -> tuple[tuple[str, ...], ...]:
        """Returns bounded groups of visually similar, distinct images.

        The signature is a quantized, resized luminance representation. It is
        review evidence for likely near duplicates, not a semantic similarity
        model or a proof that two images depict the same object.

        Args:
            limit: Number of leading samples considered.
            side: Side of the luminance thumbnail used for the signature.
            distance: Largest number of differing signature bits for two
                images to count as neighbours.

        Returns:
            Connected groups of neighbouring samples that contain more than
            one distinct content hash. Each group is a sorted tuple of
            sources; the groups are sorted.

        Raises:
            ValueError: If ``limit`` is not a positive integer or
                ``distance`` is not a non-negative integer. An invalid
                ``side`` also raises ValueError, from `Sample.fingerprint`.
        """
        count: object = limit
        if not isinstance(count, int) or isinstance(count, bool):
            logger.debug("near-duplicate sample limit is not an integer")
            raise errors.InputError("limit must be a positive integer")
        if limit <= 0:
            logger.debug("near-duplicate sample limit is not positive")
            raise errors.InputError("limit must be a positive integer")
        bits: object = distance
        if not isinstance(bits, int) or isinstance(bits, bool) or bits < 0:
            logger.debug(
                "near-duplicate distance is not a non-negative integer"
            )
            raise errors.InputError("distance must be a non-negative integer")
        candidates = self.samples[:limit]
        signatures = [
            int(sample.fingerprint(side), 16) for sample in candidates
        ]
        neighbors: dict[int, set[int]] = {
            index: set() for index in range(len(candidates))
        }
        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                if (
                    signatures[left] ^ signatures[right]
                ).bit_count() <= distance:
                    neighbors[left].add(right)
                    neighbors[right].add(left)
        groups = [
            tuple(sorted(candidates[index].source for index in component))
            for component in self.islands(neighbors)
            if len({candidates[index].content_hash for index in component}) > 1
        ]
        logger.debug(
            "found %d near-duplicate groups among %d images",
            len(groups),
            len(candidates),
        )
        return tuple(sorted(groups))

    @staticmethod
    def islands(neighbors: Mapping[int, set[int]]) -> list[set[int]]:
        """Finds the connected groups of a neighbour graph.

        Args:
            neighbors: For each node ``0..n-1``, the nodes it neighbours.

        Returns:
            The connected components that hold at least two nodes, in order of
            their smallest node.
        """
        components = []
        visited: set[int] = set()
        for start in range(len(neighbors)):
            if start in visited or not neighbors[start]:
                continue
            pending = [start]
            component: set[int] = set()
            while pending:
                current = pending.pop()
                if current in component:
                    continue
                component.add(current)
                visited.add(current)
                pending.extend(neighbors[current] - component)
            components.append(component)
        return components
