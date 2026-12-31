"""Spatial-block splitting keeps nearby features together (C12 links)."""

from scmle.data.modalities import geospatial

# Three points per cluster, all inside one block of edge `BLOCK`; clusters
# are `SPACING` apart, so each cluster is exactly one block.
BLOCK = 5.0
SPACING = 10.0
CLUSTERS = 6
SEEDS = range(10)


class TestLinkGeospatial:
    """The link geospatial tests."""

    @staticmethod
    def clustered():
        return tuple(
            geospatial.Placemark(
                identifier=f"feature-{cluster}-{member}",
                geometry={
                    "type": "Point",
                    "coordinates": [cluster * SPACING + 0.5 + member, 1.0],
                },
                label="class",
            )
            for cluster in range(CLUSTERS)
            for member in range(3)
        )

    def test_nearby_features_share_a_block_and_a_partition(self):
        # Enforces website/src/pages/docs/data.astro:284.
        # Enforces website/src/pages/docs/modalities.astro:42.
        dataset = geospatial.Dataset(features=self.clustered(), crs="EPSG:3857")
        for seed in SEEDS:
            partition = dataset.tile(
                block_size=BLOCK,
                validation_fraction=0.25,
                test_fraction=0.25,
                seed=seed,
            )
            blocks = [
                b for values in partition.tiles().values() for b in values
            ]
            assert len(blocks) == CLUSTERS
            side = {}
            for name in ("train", "validation", "test"):
                for feature in getattr(partition, name):
                    side[feature.identifier] = name
            for cluster in range(CLUSTERS):
                members = {side[f"feature-{cluster}-{m}"] for m in range(3)}
                assert len(members) == 1, (seed, cluster, members)
