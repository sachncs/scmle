"""Entity resolution: blocking, EM, clerical sample, link-then-group."""

import numpy
import pytest

from benchmarks.qualification import ingest_worlds
from scmle.assurance.ingest import entities
from scmle.contracts import qualification

FIELDS = [
    entities.Field(name="first"),
    entities.Field(name="last"),
    entities.Field(name="dob", fuzzy=False),
    entities.Field(name="addr"),
]
PASSES = [
    entities.Soundex(field="last"),
    entities.Exact(field="dob"),
    entities.Prefix(field="first", size=3),
]


class TestIngestEntities:
    """The ingest entities tests."""

    def test_string_comparators_against_known_values(self):
        assert entities.Text("martha").jaro("marhta") == pytest.approx(
            0.9444, abs=1e-4
        )
        assert entities.Text("martha").jarowinkler("marhta") == pytest.approx(
            0.9611, abs=1e-4
        )
        assert entities.Text("abc").jarowinkler("abc") == 1.0
        assert entities.Text("").jaro("a") == 0.0
        assert entities.Text("robert").soundex() == "R163"
        assert entities.Text("rupert").soundex() == "R163"
        assert entities.Text("ashcraft").soundex() == "A261"
        assert entities.Text("123").soundex() == ""

    def test_blocking_passes_union_and_skip_oversized_blocks(self):
        frame = ingest_worlds.er_world(1, 40)
        pairs, skipped = entities.Blocking(passes=PASSES).pairs(frame)
        assert pairs == sorted(set(pairs))
        assert skipped == 0
        coarse = entities.Blocking(
            passes=[entities.Prefix(field="dob", size=1)], limit=3
        ).pairs(frame)
        assert coarse[1] > 0

    def test_resolution_with_labels_reports_pair_completeness_and_recall(self):
        frame = ingest_worlds.er_world(2, 250)
        truth = frame["entity"].to_numpy()
        result = entities.Resolver(
            fields=FIELDS,
            passes=PASSES,
            labeler=lambda i, j: bool(truth[i] == truth[j]),
            reviewer="benchmark truth",
            seed=2,
        ).resolve(frame)
        pairs = entities.Blocking(passes=PASSES).pairs(frame)[0]
        quality = entities.Quality.grade(truth, result, pairs)
        assert result.tier is qualification.Tier.ATTESTED
        assert quality.completeness >= 0.95
        assert quality.recall >= 0.9
        assert result.reduction > 0.8
        assert result.estimate is not None
        low, high = result.estimate.precision[1:]
        assert 0.0 <= low <= high <= 1.0
        assert result.group <= result.t_match

    def test_unlabelled_resolution_is_unverified_and_groups_more_not_less(self):
        # Enforces website/src/pages/docs/qualification.astro:70.
        frame = ingest_worlds.er_world(3, 200)
        truth = frame["entity"].to_numpy()
        result = entities.Resolver(fields=FIELDS, passes=PASSES).resolve(frame)
        assert result.tier is qualification.Tier.UNVERIFIED
        assert result.estimate is None
        pairs = entities.Blocking(passes=PASSES).pairs(frame)[0]
        assert entities.Quality.grade(truth, result, pairs).recall >= 0.8

    def test_resolution_is_deterministic(self):
        frame = ingest_worlds.er_world(4, 120)
        first = entities.Resolver(fields=FIELDS, passes=PASSES).resolve(frame)
        second = entities.Resolver(fields=FIELDS, passes=PASSES).resolve(frame)
        assert first.groups == second.groups
        assert first.group == second.group

    def test_labeler_needs_a_named_reviewer(self):
        frame = ingest_worlds.er_world(5, 30)
        with pytest.raises(ValueError):
            entities.Resolver(
                fields=FIELDS, passes=PASSES, labeler=lambda i, j: True
            ).resolve(frame)

    def test_no_blocked_pairs_gives_singletons(self):
        frame = ingest_worlds.er_world(6, 20)
        frame["uid"] = range(len(frame))
        result = entities.Resolver(
            fields=FIELDS, passes=[entities.Exact(field="uid")]
        ).resolve(frame)
        assert result.groups == list(range(len(frame)))
        assert result.tier is qualification.Tier.UNVERIFIED

    def test_em_recovers_separated_classes(self):
        rng = numpy.random.default_rng(0)
        match = rng.random(4000) < 0.1
        levels = numpy.where(
            match[:, None],
            rng.choice([0, 1, 2], (4000, 3), p=[0.05, 0.15, 0.8]),
            rng.choice([0, 1, 2], (4000, 3), p=[0.9, 0.07, 0.03]),
        ).astype(numpy.int8)
        model = entities.Model.fit(levels)
        weights = model.weights(levels)
        assert model.prior == pytest.approx(0.1, abs=0.03)
        assert weights[match].mean() > weights[~match].mean() + 5

    def test_components_link_transitively(self):
        assert entities.Forest(5).components([(0, 1), (1, 2), (3, 4)]) == [
            0,
            0,
            0,
            3,
            3,
        ]
