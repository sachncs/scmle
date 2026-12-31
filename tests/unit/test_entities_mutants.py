"""Targeted tests for entity-resolution behaviours the main suite left open."""

import math

import numpy
import pandas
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
SMALL = pandas.DataFrame(
    {
        "first": ["anna", "anna", "bob", "bobby", "carl", "carl", None, "dina"],
        "last": [
            "smith",
            "smyth",
            "jones",
            "jones",
            "brown",
            "brown",
            "brown",
            "white",
        ],
        "dob": [
            "1990",
            "1990",
            "1980",
            "1980",
            "1970",
            "1971",
            "1970",
            None,
        ],
    }
)
SMALL_FIELDS = [
    entities.Field(name="first"),
    entities.Field(name="last"),
    entities.Field(name="dob", fuzzy=False),
]
SMALL_PASSES = [
    entities.Soundex(field="last"),
    entities.Prefix(field="dob", size=3),
]
SMALL_ENTITY = [0, 0, 1, 1, 2, 2, 2, 3]
LEVELS = numpy.array(
    [
        [2, 2, 2],
        [2, 1, 2],
        [0, 0, 0],
        [0, 0, 2],
        [1, 0, 0],
        [2, 2, -1],
        [-1, 0, 0],
        [0, 0, 0],
        [0, 1, 0],
        [2, 2, 2],
        [0, 0, 0],
        [0, 0, 0],
    ],
    dtype=numpy.int8,
)


STOPPING_CASES = [
    (
        "prior",
        [
            [2, 1, 2],
            [2, 2, 2],
            [2, 2, 2],
            [2, 2, 1],
            [2, 2, 1],
            [2, 2, 2],
            [2, -1, 2],
        ],
        1e-6,
        44,
    ),
    (
        "match",
        [[0, 0]] * 10
        + [[-1, 0], [1, 1]]
        + [[0, 0]] * 6
        + [[-1, 0], [0, -1], [0, -1], [0, 0], [0, -1], [0, -1]]
        + [[0, 0]] * 9,
        1e-6,
        7,
    ),
    (
        "other",
        [
            [v]
            for v in (
                *(2, -1, 2, 2, 2, 1, -1, 2, -1, 1, 1, 2, 2, 2, 1),
                *(2, -1, -1, 2, 2, 0, 2, 2, 2, 1, 1, 2, 1, -1, 2),
            )
        ],
        1e-3,
        4,
    ),
]


class TestEntitiesMutants:
    """The entities mutants tests."""

    @staticmethod
    def small_labeler(i, j):
        return SMALL_ENTITY[i] == SMALL_ENTITY[j]

    def test_normalize_handles_missing_values_and_punctuation(self):
        assert entities.Text.normalize(None) == ""
        assert entities.Text.normalize(float("nan")) == ""
        assert entities.Text.normalize(" A-b 1_") == "ab1"
        assert entities.Text.normalize(12) == "12"
        assert entities.Text.normalize(1.5) == "15"
        assert entities.Text.normalize("O'Brien") == "obrien"

    def test_jaro_matches_published_values(self):
        assert entities.Text("dixon").jaro("dicksonx") == pytest.approx(
            0.7667, abs=1e-4
        )
        assert entities.Text("crate").jaro("trace") == pytest.approx(
            0.7333, abs=1e-4
        )
        assert entities.Text("jones").jaro("johnson") == pytest.approx(
            0.7905, abs=1e-4
        )
        assert entities.Text("dwayne").jaro("duane") == pytest.approx(
            0.8222, abs=1e-4
        )
        assert entities.Text("abcd").jaro("abdc") == pytest.approx(
            0.9167, abs=1e-4
        )
        assert entities.Text("abc").jaro("xbc") == pytest.approx(
            0.7778, abs=1e-4
        )
        assert entities.Text("abcde").jaro("abcdef") == pytest.approx(
            0.9444, abs=1e-4
        )

    def test_jaro_is_zero_without_a_match_and_for_one_empty_string(self):
        assert entities.Text("a").jaro("b") == 0.0
        assert entities.Text("xy").jaro("yx") == 0.0
        assert entities.Text("xyz").jaro("yxz") == pytest.approx(
            (1 / 3 + 1 / 3 + 1) / 3
        )
        assert entities.Text("abc").jaro("") == 0.0
        assert entities.Text("").jaro("abc") == 0.0
        assert entities.Text("").jaro("") == 1.0
        assert entities.Text("abcdef").jaro("uvwxyz") == 0.0

    def test_jaro_looks_only_within_the_match_window(self):
        assert entities.Text("abcdefgh").jaro("xbcdefgh") == pytest.approx(
            (7 / 8 + 7 / 8 + 1.0) / 3
        )
        assert entities.Text("abcdefghij").jaro("jbcdefghia") == pytest.approx(
            (8 / 10 + 8 / 10 + 1.0) / 3
        )
        assert entities.Text("aaaaabbbbb").jaro("bbbbbaaaaa") == pytest.approx(
            (8 / 10 + 8 / 10 + 4 / 8) / 3
        )
        assert entities.Text("abcdef").jaro("defabc") == 0.0

    def test_jaro_winkler_rewards_a_common_prefix_of_up_to_four(self):
        assert entities.Text("dixon").jarowinkler("dicksonx") == pytest.approx(
            0.8133, abs=1e-4
        )
        assert entities.Text("dwayne").jarowinkler("duane") == pytest.approx(
            0.84, abs=1e-4
        )
        assert entities.Text("crate").jarowinkler("trace") == pytest.approx(
            0.7333, abs=1e-4
        )
        assert entities.Text("abcdef").jarowinkler("abcxyz") == pytest.approx(
            0.7667, abs=1e-4
        )
        assert entities.Text("abcde").jarowinkler("abcdef") == pytest.approx(
            0.9667, abs=1e-4
        )
        assert entities.Text("abcdxyz").jarowinkler("abcdxyw") == pytest.approx(
            entities.Text("abcdxyz").jaro("abcdxyw")
            + 4 * 0.1 * (1 - entities.Text("abcdxyz").jaro("abcdxyw"))
        )

    def test_jaro_winkler_of_strings_shorter_than_the_prefix_window(self):
        assert entities.Text("ab").jarowinkler("abc") == pytest.approx(
            entities.Text("ab").jaro("abc")
            + 2 * 0.1 * (1 - entities.Text("ab").jaro("abc"))
        )
        assert entities.Text("a").jarowinkler("") == 0.0
        assert entities.Text("").jarowinkler("") == 1.0

    def test_soundex_known_codes(self):
        assert entities.Text("tymczak").soundex() == "T522"
        assert entities.Text("pfister").soundex() == "P236"
        assert entities.Text("honeyman").soundex() == "H555"
        assert entities.Text("rubin").soundex() == "R150"
        assert entities.Text("jackson").soundex() == "J250"
        assert entities.Text("a").soundex() == "A000"
        assert entities.Text("lee").soundex() == "L000"
        assert entities.Text("Ab1").soundex() == "A100"
        assert entities.Text("ashcraft").soundex() == "A261"
        assert entities.Text("bbb").soundex() == "B000"
        assert entities.Text("bpb").soundex() == "B000"

    def test_pass_keys_by_kind(self):
        assert entities.Exact(field="f").key("Ab-1") == "ab1"
        assert entities.Prefix(field="f").key("abcdef") == "abc"
        assert entities.Prefix(field="f", size=2).key("abcdef") == "ab"
        assert entities.Soundex(field="f").key("Robert") == "R163"
        assert entities.Prefix(field="f").size == 3
        assert entities.Exact(field="f").kind == "exact"

    def test_pass_key_of_a_blank_value_is_empty_for_every_kind(self):
        for kind in ("exact", "prefix", "soundex"):
            rule = entities.Pass.build(kind=kind, field="f")
            assert rule.key(None) == ""
            assert rule.key(float("nan")) == ""
            assert rule.key("--") == ""

    def test_an_unknown_blocking_kind_is_refused(self):
        with pytest.raises(
            ValueError, match="unknown blocking kind: metaphone"
        ):
            entities.Pass.build(kind="metaphone", field="f").key("abc")

    def test_blocks_at_the_limit_are_compared_and_larger_ones_are_skipped(self):
        frame = pandas.DataFrame({"k": ["a", "a", "a", "b", "b"]})
        rule = [entities.Exact(field="k")]
        assert entities.Blocking(passes=rule, limit=3).pairs(frame) == (
            [(0, 1), (0, 2), (1, 2), (3, 4)],
            0,
        )
        assert entities.Blocking(passes=rule, limit=2).pairs(frame) == (
            [(3, 4)],
            1,
        )

    def test_every_skipped_block_is_counted_and_later_blocks_still_run(self):
        frame = pandas.DataFrame(
            {
                "k": ["a", "a", "a", "b", "b", "b", "c", "c"],
                "j": list("xxyyzzzz"),
            }
        )
        pairs, skipped = entities.Blocking(
            passes=[entities.Exact(field="k")], limit=2
        ).pairs(frame)
        assert pairs == [(6, 7)]
        assert skipped == 2
        both = entities.Blocking(
            passes=[entities.Exact(field="k"), entities.Exact(field="j")],
            limit=2,
        ).pairs(frame)
        assert both == ([(0, 1), (2, 3), (6, 7)], 3)

    def test_blank_keys_are_not_blocked_and_pairs_are_not_repeated(self):
        frame = pandas.DataFrame(
            {"k": ["a", None, "a", "", "a"], "j": [1, 1, 1, 1, 2]}
        )
        pairs, skipped = entities.Blocking(
            passes=[
                entities.Exact(field="k"),
                entities.Prefix(field="k", size=1),
            ]
        ).pairs(frame)
        assert pairs == [(0, 2), (0, 4), (2, 4)]
        assert skipped == 0

    def test_candidate_pairs_default_block_limit_is_two_hundred(self):
        frame = pandas.DataFrame({"k": ["a"] * 201 + ["b"] * 200})
        pairs, skipped = entities.Blocking(
            passes=[entities.Exact(field="k")]
        ).pairs(frame)
        assert skipped == 1
        assert len(pairs) == 200 * 199 // 2

    def test_compare_levels_for_each_field_and_pair(self):
        pairs = entities.Blocking(passes=SMALL_PASSES).pairs(SMALL)[0]
        assert pairs == [(0, 1), (2, 3), (4, 5), (4, 6), (5, 6)]
        levels = entities.Resolver(fields=SMALL_FIELDS).compare(SMALL, pairs)
        assert levels.dtype == numpy.int8
        assert levels.tolist() == [
            [2, 1, 2],
            [1, 2, 2],
            [2, 2, 0],
            [-1, 2, 2],
            [-1, 2, 0],
        ]

    def test_a_missing_value_on_either_side_gives_missing(self):
        frame = pandas.DataFrame(
            {"a": ["x", None, "x", None], "b": ["x", "x", None, None]}
        )
        levels = entities.Resolver(
            fields=[entities.Field(name="a"), entities.Field(name="b")]
        ).compare(frame, [(0, 1), (0, 2), (1, 3)])
        assert levels.tolist() == [[-1, 2], [2, -1], [-1, -1]]

    def test_exact_fields_never_report_a_similar_level(self):
        frame = pandas.DataFrame(
            {"a": ["martha", "marhta"], "b": ["martha", "marhta"]}
        )
        levels = entities.Resolver(
            fields=[
                entities.Field(name="a"),
                entities.Field(name="b", fuzzy=False),
            ]
        ).compare(frame, [(0, 1)])
        assert levels.tolist() == [[1, 0]]

    def test_similarity_cut_is_inclusive_at_the_threshold(self, monkeypatch):
        frame = pandas.DataFrame({"a": ["xx", "yy"]})
        monkeypatch.setattr(
            entities.Text,
            "jarowinkler",
            lambda text, other: entities.SIMILAR_AT,
        )
        assert entities.Resolver(fields=[entities.Field(name="a")]).compare(
            frame, [(0, 1)]
        ).tolist() == [[1]]
        monkeypatch.setattr(
            entities.Text,
            "jarowinkler",
            lambda text, other: entities.SIMILAR_AT - 1e-9,
        )
        assert entities.Resolver(fields=[entities.Field(name="a")]).compare(
            frame, [(0, 1)]
        ).tolist() == [[0]]

    def test_weights_add_zero_for_a_missing_field(self):
        model = entities.Model.fit(LEVELS)
        weights = model.weights(LEVELS)
        assert weights.round(4).tolist() == [
            42.4481,
            23.9316,
            -59.187,
            -36.4481,
            -56.6021,
            39.4481,
            -39.4778,
            -59.187,
            -38.4481,
            42.4481,
            -59.187,
            -59.187,
        ]
        only = numpy.array([[-1, -1, -1]], dtype=numpy.int8)
        assert model.weights(only).tolist() == [0.0]
        one = numpy.array(
            [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=numpy.int8
        )
        single = model.weights(one)
        expected = [
            math.log2(model.m[col][2] / model.u[col][2]) for col in range(3)
        ]
        assert single.tolist() == pytest.approx(expected)

    def test_em_converges_to_a_known_fixed_point(self):
        model = entities.Model.fit(LEVELS)
        assert model.iterations == 6
        assert model.prior == pytest.approx(1 / 3, abs=1e-6)
        assert model.m.round(6).tolist() == [
            [1e-6, 1e-6, 1.0],
            [1e-6, 0.25, 0.75],
            [1e-6, 1e-6, 1.0],
        ]
        assert model.u.round(6).tolist() == [
            [0.857143, 0.142857, 1e-6],
            [0.875, 0.125, 1e-6],
            [0.875, 1e-6, 0.125],
        ]

    def test_em_stops_at_the_iteration_cap_and_reports_it(self):
        zero = entities.Model.fit(LEVELS, iterations=0)
        assert zero.iterations == 0
        assert zero.prior == 0.05
        assert zero.m.tolist() == [[0.05, 0.15, 0.8]] * 3
        assert zero.u.tolist() == [[0.9, 0.07, 0.03]] * 3
        one = entities.Model.fit(LEVELS, iterations=1)
        assert one.iterations == 1
        assert one.prior == pytest.approx(0.33040558, abs=1e-7)
        assert one.m.round(6).tolist() == [
            [0.001185, 8.8e-05, 0.998727],
            [0.001226, 0.249197, 0.749577],
            [0.000299, 1e-06, 0.999701],
        ]
        assert one.u.round(6).tolist() == [
            [0.852175, 0.142091, 0.005734],
            [0.870569, 0.125943, 0.003488],
            [0.873893, 1e-06, 0.126107],
        ]
        three = entities.Model.fit(LEVELS, iterations=3)
        assert three.iterations == 3
        assert three.m.round(6).tolist() == [
            [1e-06, 1e-06, 1.0],
            [1e-06, 0.249997, 0.750003],
            [1e-06, 1e-06, 1.0],
        ]

    def test_a_loose_tolerance_stops_earlier(self):
        assert entities.Model.fit(LEVELS, tol=1e-3).iterations == 3
        assert entities.Model.fit(LEVELS, tol=1e-8).iterations == 6
        assert (
            entities.Model.fit(LEVELS, iterations=400, tol=0.0).iterations
            == 400
        )

    def test_parameters_are_floored_and_the_prior_is_kept_inside_the_unit_interval(
        self,
    ):
        agree = entities.Model.fit(numpy.full((6, 2), 2, dtype=numpy.int8))
        assert agree.prior <= 1 - 1e-6
        assert agree.m.min() == 1e-6
        assert agree.u.min() == 1e-6
        assert agree.m.max() <= 1.0
        disagree = entities.Model.fit(numpy.zeros((6, 2), dtype=numpy.int8))
        assert disagree.prior >= 1e-6
        assert disagree.m.min() == 1e-6
        assert disagree.u.min() == 1e-6
        assert disagree.m[0].tolist() == [1.0, 1e-6, 1e-6]

    def test_a_column_that_is_always_missing_keeps_the_starting_rates(self):
        levels = numpy.array(
            [[2, -1], [0, -1], [2, -1], [0, -1]], dtype=numpy.int8
        )
        model = entities.Model.fit(levels)
        assert model.m[1].tolist() == pytest.approx([0.05, 0.15, 0.8])
        assert model.u[1].tolist() == pytest.approx([0.9, 0.07, 0.03])

    def test_rates_are_updated_from_even_a_single_seen_pair(self):
        levels = numpy.array(
            [[2, -1], [0, -1], [2, -1], [0, 1]], dtype=numpy.int8
        )
        model = entities.Model.fit(levels)
        assert model.iterations == 2
        assert model.prior == pytest.approx(0.29425633, abs=1e-6)
        assert model.m.round(6).tolist() == [
            [0.007767, 1e-06, 0.992233],
            [1e-06, 1.0, 1e-06],
        ]
        assert model.u.round(6).tolist() == [
            [0.705234, 1e-06, 0.294766],
            [1e-06, 1.0, 1e-06],
        ]

    def test_em_on_separated_classes_is_deterministic_and_pins_the_prior(self):
        first = entities.Model.fit(LEVELS)
        second = entities.Model.fit(LEVELS)
        assert first.prior == second.prior
        assert first.m.tolist() == second.m.tolist()

    def test_components_use_the_smallest_index_as_the_group_id(self):
        assert entities.Forest(6).components([(5, 4), (4, 3), (1, 0)]) == [
            0,
            0,
            2,
            3,
            3,
            3,
        ]
        assert entities.Forest(4).components([]) == [0, 1, 2, 3]
        assert entities.Forest(0).components([]) == []
        assert entities.Forest(5).components([(4, 0), (3, 4)]) == [
            0,
            1,
            2,
            0,
            0,
        ]
        assert entities.Forest(7).components(
            [(6, 5), (5, 4), (3, 2), (4, 3)]
        ) == [
            0,
            1,
            2,
            2,
            2,
            2,
            2,
        ]

    def test_geometric_bands_thin_out_at_the_top(self):
        def sizes(total, bands):
            return [
                len(b)
                for b in entities.Sample.stratify(numpy.arange(total), bands)
            ]

        assert sizes(1024, 4) == [512, 256, 128, 128]
        assert sizes(100, 5) == [50, 25, 13, 6, 6]
        assert sizes(10, 10) == [5, 3, 1, 1]
        assert sizes(100, 1) == [100]
        assert sizes(100, 2) == [50, 50]
        assert sizes(100, 3) == [50, 25, 25]
        assert sizes(0, 4) == []
        assert sizes(1, 4) == [1]

    def test_geometric_bands_cover_the_order_without_overlap(self):
        order = numpy.arange(37)[::-1]
        bands = entities.Sample.stratify(order, 5)
        assert numpy.concatenate(bands).tolist() == order.tolist()
        assert bands[0][0] == order[0]

    def test_band_and_estimate_serialize_their_fields(self):
        band = entities.Band(low=-1.0, high=2.0, pairs=10, sampled=4, matches=3)
        assert band.encode() == {
            "low": -1.0,
            "high": 2.0,
            "pairs": 10,
            "sampled": 4,
            "matches": 3,
        }
        estimate = entities.Estimate(
            precision=(0.5, 0.1, 0.9),
            recall=(0.6, 0.2, 1.0),
            bands=(band,),
            reviewer="rv",
        )
        assert estimate.encode() == {
            "precision": [0.5, 0.1, 0.9],
            "recall": [0.6, 0.2, 1.0],
            "bands": [band.encode()],
            "reviewer": "rv",
        }

    @staticmethod
    def stratified_inputs():
        rng = numpy.random.default_rng(5)
        weights = rng.normal(size=300)
        pairs = [(i, i + 1) for i in range(300)]

        def labeler(i, j):
            return (i * 7 + 3) % 5 == 0 or bool(weights[i] > 1.0)

        return weights, pairs, labeler

    @staticmethod
    def band_rows(estimate):
        return [
            (
                round(b.low, 4),
                round(b.high, 4),
                b.pairs,
                b.sampled,
                int(b.matches),
            )
            for b in estimate.bands
        ]

    def test_the_clerical_sample_and_intervals_are_pinned(self):
        weights, pairs, labeler = self.stratified_inputs()
        estimate = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=6,
            seed=3,
        ).appraise(0.5)
        assert estimate.reviewer == "rev"
        assert estimate.precision == pytest.approx(
            (0.5585714285714285, 0.43954091782346444, 0.7421331044644154)
        )
        assert estimate.recall == pytest.approx(
            (0.6099843993759749, 0.3697416238335117, 0.9229204680275614)
        )
        assert self.band_rows(estimate) == [
            (-2.3979, -0.07, 150, 6, 0),
            (-0.0631, 0.6308, 75, 6, 1),
            (0.6389, 1.0929, 38, 6, 1),
            (1.136, 1.5484, 19, 6, 6),
            (1.5908, 1.8533, 9, 6, 6),
            (1.8756, 1.9505, 5, 5, 5),
            (2.16, 2.4317, 2, 2, 2),
            (2.6926, 2.6926, 1, 1, 1),
            (2.7736, 2.7736, 1, 1, 1),
        ]

    def test_a_smaller_sample_per_band_changes_the_labels_drawn(self):
        weights, pairs, labeler = self.stratified_inputs()
        estimate = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=4,
            seed=3,
        ).appraise(0.5)
        assert estimate.precision == pytest.approx(
            (0.6915555555555556, 0.4954203340508876, 0.8965612056857264)
        )
        assert [b.sampled for b in estimate.bands] == [
            4,
            4,
            4,
            4,
            4,
            4,
            2,
            1,
            1,
        ]

    def test_fewer_bands_and_draws_are_honoured(self):
        weights, pairs, labeler = self.stratified_inputs()
        estimate = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=6,
            seed=4,
        ).appraise(0.5, bands=5, draws=50)
        assert len(estimate.bands) == 5
        assert estimate.precision == pytest.approx(
            (0.6390476190476191, 0.47991258476574156, 0.8442908626724664)
        )
        assert estimate.recall == pytest.approx(
            (0.49851411589895994, 0.35567337550585165, 0.8052533895434254)
        )

    def test_a_threshold_equal_to_a_band_edge_counts_that_band_as_linked(self):
        weights, pairs, labeler = self.stratified_inputs()
        everything = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=6,
            seed=3,
        ).appraise(-math.inf)
        edge = everything.bands[3].low
        at = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=6,
            seed=3,
        ).appraise(edge)
        above = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="rev",
            quota=6,
            seed=3,
        ).appraise(math.nextafter(edge, math.inf))
        assert at.precision[0] != above.precision[0]
        assert at.recall[0] > above.recall[0]

    def test_nothing_linked_gives_zero_precision_and_recall(self):
        weights, pairs, labeler = self.stratified_inputs()
        estimate = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="r",
            quota=6,
            seed=1,
        ).appraise(math.inf)
        assert estimate.precision == (0.0, 0.0, 0.0)
        assert estimate.recall == (0.0, 0.0, 0.0)

    def test_a_single_pair_is_fully_linked(self):
        estimate = entities.Sample(
            weights=numpy.array([1.0]),
            pairs=[(0, 1)],
            labeler=lambda i, j: True,
            reviewer="r",
            quota=3,
            seed=1,
        ).appraise(-math.inf)
        assert estimate.precision[0] == 0.75
        assert estimate.recall == (1.0, 1.0, 1.0)
        assert estimate.precision[1] == pytest.approx(0.15280215212003773)
        assert estimate.precision[2] == pytest.approx(0.999696770194363)
        assert self.band_rows(estimate) == [(1.0, 1.0, 1, 1, 1)]

    def test_tied_weights_are_banded_in_input_order(self):
        weights = numpy.zeros(200)
        pairs = [(i, i + 1) for i in range(200)]
        estimate = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=lambda i, j: i % 3 == 0,
            reviewer="r",
            quota=5,
            seed=2,
        ).appraise(0.0)
        assert [
            (b.pairs, b.sampled, int(b.matches)) for b in estimate.bands
        ] == [
            (100, 5, 1),
            (50, 5, 2),
            (25, 5, 2),
            (13, 5, 2),
            (6, 5, 1),
            (3, 3, 1),
            (2, 2, 1),
            (1, 1, 0),
        ]
        assert estimate.precision == pytest.approx(
            (0.3277083333333334, 0.16429622176081246, 0.5315210019721369)
        )

    def test_the_clerical_sample_depends_on_the_seed(self):
        weights, pairs, labeler = self.stratified_inputs()
        first = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="r",
            quota=6,
            seed=3,
        ).appraise(0.5)
        again = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="r",
            quota=6,
            seed=3,
        ).appraise(0.5)
        other = entities.Sample(
            weights=weights,
            pairs=pairs,
            labeler=labeler,
            reviewer="r",
            quota=6,
            seed=4,
        ).appraise(0.5)
        assert first == again
        assert first.precision != other.precision

    def test_thresholds_scan_the_bands_from_the_top(self):
        bands = (
            entities.Band(
                low=-5.0, high=-1.0, pairs=100, sampled=10, matches=0
            ),
            entities.Band(low=0.0, high=2.0, pairs=20, sampled=10, matches=3),
            entities.Band(low=3.0, high=5.0, pairs=10, sampled=10, matches=6),
            entities.Band(low=6.0, high=9.0, pairs=4, sampled=4, matches=4),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.95) == (6.0, 3.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.8) == (6.0, 3.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.6) == (3.0, 3.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.0) == (-5.0, 3.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(1.0) == (6.0, 3.0)

    def test_cumulative_precision_is_counted_in_pairs_not_in_bands(self):
        bands = (
            entities.Band(low=0.0, high=1.0, pairs=10, sampled=10, matches=5),
            entities.Band(low=2.0, high=3.0, pairs=2, sampled=2, matches=2),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.5) == (0.0, 0.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.6) == (2.0, 0.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.9) == (2.0, 0.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(1.0) == (2.0, 0.0)

    def test_a_band_with_no_sampled_pairs_has_a_zero_rate(self):
        bands = (
            entities.Band(low=1.0, high=2.0, pairs=5, sampled=0, matches=0),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.5) == (math.inf, math.inf)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.0) == (1.0, math.inf)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=(),
            reviewer="",
        ).cutoffs(0.5) == (math.inf, math.inf)

    def test_a_match_rate_of_exactly_one_half_makes_the_group_threshold(self):
        bands = (
            entities.Band(low=4.0, high=5.0, pairs=8, sampled=2, matches=1),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.99) == (math.inf, 4.0)
        below = (
            entities.Band(low=4.0, high=5.0, pairs=8, sampled=3, matches=1),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(below),
            reviewer="",
        ).cutoffs(0.99) == (math.inf, math.inf)

    def test_precision_exactly_at_the_target_is_enough(self):
        bands = (
            entities.Band(low=4.0, high=5.0, pairs=4, sampled=4, matches=3),
        )
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.75) == (4.0, 4.0)
        assert entities.Estimate(
            precision=(0.0, 0.0, 0.0),
            recall=(0.0, 0.0, 0.0),
            bands=tuple(bands),
            reviewer="",
        ).cutoffs(0.76) == (math.inf, 4.0)

    def test_lowest_weight_of_nothing_is_infinite(self):
        weights = numpy.array([3.0, 1.0, 2.0])
        assert (
            entities.Sample(weights=weights, pairs=()).weakest(weights > 1.5)
            == 2.0
        )
        assert (
            entities.Sample(weights=weights, pairs=()).weakest(weights > 5)
            == math.inf
        )
        assert (
            entities.Sample(weights=weights, pairs=()).weakest(weights >= 1.0)
            == 1.0
        )

    def test_resolution_without_labels_on_a_tiny_table_is_pinned(self):
        result = entities.Resolver(
            fields=SMALL_FIELDS, passes=SMALL_PASSES
        ).resolve(SMALL)
        assert result.groups == [0, 0, 2, 2, 4, 5, 4, 7]
        assert result.links == ((0, 1), (2, 3), (4, 6))
        assert result.group == pytest.approx(19.346605467484476)
        assert result.t_match == pytest.approx(19.346605467484476)
        assert result.compared == 5
        assert result.reduction == pytest.approx(1 - 5 / 28)
        assert result.blocks == 0
        assert result.estimate is None
        assert result.tier is qualification.Tier.UNVERIFIED
        assert result.model.iterations == 23
        assert result.model.prior == pytest.approx(0.6, abs=1e-5)

    def test_resolution_with_labels_on_a_tiny_table_is_pinned(self):
        result = entities.Resolver(
            fields=SMALL_FIELDS,
            passes=SMALL_PASSES,
            labeler=self.small_labeler,
            reviewer="x",
            quota=2,
            seed=1,
        ).resolve(SMALL)
        assert result.groups == [0, 0, 2, 2, 4, 4, 4, 7]
        assert result.links == ((0, 1), (2, 3), (4, 5), (4, 6), (5, 6))
        assert result.group == pytest.approx(-21.516529867789284)
        assert result.t_match == pytest.approx(-21.516529867789284)
        assert result.tier is qualification.Tier.ATTESTED
        assert result.estimate.reviewer == "x"
        assert result.estimate.precision == pytest.approx(
            (0.8, 0.48450644485082595, 0.9774811741358)
        )
        assert result.estimate.recall == pytest.approx((1.0, 1.0, 1.0))
        assert self.band_rows(result.estimate) == [
            (-21.5165, 19.3466, 3, 2, 2),
            (37.2782, 37.2782, 1, 1, 1),
            (38.2782, 38.2782, 1, 1, 1),
        ]

    def test_to_dict_of_a_labelled_resolution_has_every_field(self):
        result = entities.Resolver(
            fields=SMALL_FIELDS,
            passes=SMALL_PASSES,
            labeler=self.small_labeler,
            reviewer="x",
            quota=2,
            seed=1,
        ).resolve(SMALL)
        document = result.encode()
        assert set(document) == {
            "tier",
            "thresholds",
            "compared_pairs",
            "reduction",
            "skipped",
            "links",
            "groups",
            "records",
            "model",
            "estimate",
        }
        assert document["tier"] == "attested"
        assert document["thresholds"]["group"] == result.group
        assert document["thresholds"]["linkage"] == result.t_match
        assert document["compared_pairs"] == 5
        assert document["reduction"] == result.reduction
        assert document["skipped"] == 0
        assert document["links"] == 5
        assert document["groups"] == 4
        assert document["records"] == 8
        assert set(document["model"]) == {"prior", "m", "u", "iterations"}
        assert document["model"]["prior"] == result.model.prior
        assert document["model"]["m"] == result.model.m.tolist()
        assert document["model"]["u"] == result.model.u.tolist()
        assert document["model"]["iterations"] == result.model.iterations
        assert document["estimate"] == result.estimate.encode()

    def test_to_dict_of_an_unlabelled_resolution_has_no_estimate(self):
        result = entities.Resolver(
            fields=SMALL_FIELDS, passes=SMALL_PASSES
        ).resolve(SMALL)
        document = result.encode()
        assert document["estimate"] is None
        assert document["tier"] == "unverified"
        assert document["links"] == 3
        assert document["groups"] == 5
        assert document["records"] == 8

    def test_a_labeler_without_a_reviewer_is_refused_with_a_message(self):
        with pytest.raises(
            ValueError, match=r"^a labeler needs a named reviewer$"
        ):
            entities.Resolver(
                fields=SMALL_FIELDS,
                passes=SMALL_PASSES,
                labeler=self.small_labeler,
            ).resolve(SMALL)
        with pytest.raises(
            ValueError, match=r"^a labeler needs a named reviewer$"
        ):
            entities.Resolver(
                fields=SMALL_FIELDS,
                passes=SMALL_PASSES,
                labeler=self.small_labeler,
                reviewer="   ",
            ).resolve(SMALL)

    def test_without_blocked_pairs_every_record_is_alone_with_an_empty_model(
        self,
    ):
        frame = SMALL.copy()
        frame["uid"] = range(len(frame))
        result = entities.Resolver(
            fields=SMALL_FIELDS, passes=[entities.Exact(field="uid")]
        ).resolve(frame)
        assert result.groups == list(range(8))
        assert result.links == ()
        assert result.group == math.inf
        assert result.t_match == math.inf
        assert result.compared == 0
        assert result.reduction == 1.0
        assert result.blocks == 0
        assert result.estimate is None
        assert result.tier is qualification.Tier.UNVERIFIED
        assert result.model.prior == 0.0
        assert result.model.iterations == 0
        assert result.model.m.tolist() == [[1.0, 1.0, 1.0]] * 3
        assert result.model.u.tolist() == [[1.0, 1.0, 1.0]] * 3
        assert result.encode()["groups"] == 8

    def test_one_block_compares_every_pair_inside_it(self):
        frame = pandas.DataFrame({"k": ["a"] * 5, "v": list("abcde")})
        result = entities.Resolver(
            fields=[entities.Field(name="v")],
            passes=[entities.Exact(field="k")],
        ).resolve(frame)
        assert result.compared == 10
        assert result.reduction == 0.0

    def test_an_empty_record_set_resolves_to_nothing(self):
        frame = pandas.DataFrame({"k": [], "v": []})
        result = entities.Resolver(
            fields=[entities.Field(name="v")],
            passes=[entities.Exact(field="k")],
        ).resolve(frame)
        assert result.groups == []
        assert result.reduction == 1.0
        assert result.compared == 0
        one = pandas.DataFrame({"k": ["a"], "v": ["x"]})
        single = entities.Resolver(
            fields=[entities.Field(name="v")],
            passes=[entities.Exact(field="k")],
        ).resolve(one)
        assert single.groups == [0]
        assert single.reduction == 1.0

    def test_oversized_blocks_are_reported_by_the_resolution(self):
        frame = pandas.DataFrame(
            {"k": ["a"] * 201 + ["b", "b"], "v": ["x"] * 203}
        )
        result = entities.Resolver(
            fields=[entities.Field(name="v")],
            passes=[entities.Exact(field="k")],
        ).resolve(frame)
        assert result.blocks == 1
        assert result.compared == 1
        assert result.reduction == pytest.approx(1 - 1 / (203 * 202 / 2))

    def test_the_reduction_ratio_counts_all_unordered_pairs(self):
        frame = pandas.DataFrame({"k": ["a", "a", "b", "c"], "v": list("wxyz")})
        result = entities.Resolver(
            fields=[entities.Field(name="v")],
            passes=[entities.Exact(field="k")],
        ).resolve(frame)
        assert result.compared == 1
        assert result.reduction == pytest.approx(1 - 1 / 6)

    @pytest.fixture(scope="module")
    def world(self):
        return ingest_worlds.er_world(3, 200)

    def test_unlabelled_thresholds_come_from_the_posterior(self, world):
        result = entities.Resolver(fields=FIELDS, passes=PASSES).resolve(world)
        document = result.encode()
        assert document["tier"] == "unverified"
        assert result.group == pytest.approx(8.609669212785187)
        assert result.t_match == pytest.approx(9.651041949752166)
        assert document["compared_pairs"] == 2241
        assert document["reduction"] == pytest.approx(0.9483223797993774)
        assert document["links"] == 95
        assert document["groups"] == 200
        assert document["records"] == 295
        assert document["model"]["iterations"] == 15
        assert document["model"]["prior"] == pytest.approx(0.04229401343261634)

    def test_a_lower_precision_target_lowers_the_match_threshold(self, world):
        result = entities.Resolver(
            fields=FIELDS, passes=PASSES, precision=0.6
        ).resolve(world)
        assert result.t_match == pytest.approx(8.609669212785187)
        assert result.group == pytest.approx(8.609669212785187)
        assert len(result.links) == 95
        strict = entities.Resolver(
            fields=FIELDS, passes=PASSES, precision=0.999
        ).resolve(world)
        assert strict.t_match >= result.t_match
        assert strict.group == result.group

    def test_the_group_threshold_never_exceeds_the_match_threshold(self, world):
        for target in (0.1, 0.5, 0.9, 0.99):
            result = entities.Resolver(
                fields=FIELDS, passes=PASSES, precision=target
            ).resolve(world)
            assert result.group <= result.t_match

    def test_labelled_resolution_of_a_world_is_pinned(self, world):
        truth = world["entity"].to_numpy()
        result = entities.Resolver(
            fields=FIELDS,
            passes=PASSES,
            labeler=lambda i, j: bool(truth[i] == truth[j]),
            reviewer="rv",
            quota=20,
            seed=2,
        ).resolve(world)
        document = result.encode()
        assert document["tier"] == "attested"
        assert result.group == pytest.approx(28.54123776491317)
        assert result.t_match == pytest.approx(28.54123776491317)
        assert document["links"] == 75
        assert document["groups"] == 220
        assert result.estimate.precision == pytest.approx(
            (0.963471177944862, 0.9073940542063113, 0.9937461081026095)
        )
        assert result.estimate.recall == pytest.approx(
            (0.5091312429937044, 0.27013406700861425, 0.8050849466367271)
        )
        assert result.estimate.reviewer == "rv"
        assert len(result.estimate.bands) == 10

    def test_the_seed_and_the_sample_size_reach_the_clerical_sample(
        self, world
    ):
        truth = world["entity"].to_numpy()

        def labeler(i, j):
            return bool(truth[i] == truth[j])

        base = entities.Resolver(
            fields=FIELDS,
            passes=PASSES,
            labeler=labeler,
            reviewer="r",
            quota=20,
            seed=2,
        ).resolve(world)
        other_seed = entities.Resolver(
            fields=FIELDS,
            passes=PASSES,
            labeler=labeler,
            reviewer="r",
            quota=20,
            seed=9,
        ).resolve(world)
        smaller = entities.Resolver(
            fields=FIELDS,
            passes=PASSES,
            labeler=labeler,
            reviewer="r",
            quota=5,
            seed=2,
        ).resolve(world)
        assert other_seed.estimate.precision != base.estimate.precision
        assert smaller.estimate.precision != base.estimate.precision
        assert max(b.sampled for b in smaller.estimate.bands) == 5

    def test_measure_quality_counts_pairs_inside_entities_and_groups(self):
        resolution = entities.Resolution(
            groups=[0, 0, 0, 3, 3, 5],
            links=(),
            group=0.0,
            t_match=0.0,
            model=entities.Model(
                prior=0.0,
                m=numpy.ones((1, 3)),
                u=numpy.ones((1, 3)),
                iterations=0,
            ),
            compared=0,
            reduction=1.0,
            blocks=0,
            estimate=None,
            tier=qualification.Tier.UNVERIFIED,
        )
        entity = ["a", "a", "b", "b", "b", "c"]
        pairs = [(0, 1), (2, 3), (3, 4), (0, 5)]
        quality = entities.Quality.grade(entity, resolution, pairs)
        truth = {(0, 1), (2, 3), (2, 4), (3, 4)}
        assert quality.matches == len(truth) == 4
        assert quality.pairs == 2
        assert quality.completeness == pytest.approx(3 / 4)
        assert quality.recall == pytest.approx(2 / 4)
        assert quality.spurious == 2
        low, high = quality.interval
        assert 0.0 < low < 0.5 < high < 1.0

    def test_measure_quality_of_three_member_groups_counts_every_pair(self):
        resolution = entities.Resolution(
            groups=[0, 0, 0, 0],
            links=(),
            group=0.0,
            t_match=0.0,
            model=entities.Model(
                prior=0.0,
                m=numpy.ones((1, 3)),
                u=numpy.ones((1, 3)),
                iterations=0,
            ),
            compared=0,
            reduction=1.0,
            blocks=0,
            estimate=None,
            tier=qualification.Tier.UNVERIFIED,
        )
        quality = entities.Quality.grade(["a", "b", "c", "d"], resolution, [])
        assert quality.matches == 0
        assert quality.spurious == 6
        triple = entities.Quality.grade(
            ["a", "a", "a", "d"], resolution, [(0, 1)]
        )
        assert triple.matches == 3
        assert triple.pairs == 3
        assert triple.spurious == 3
        assert triple.completeness == pytest.approx(1 / 3)

    def test_measure_quality_without_true_matches_is_perfect_by_convention(
        self,
    ):
        resolution = entities.Resolution(
            groups=[0, 1, 2],
            links=(),
            group=0.0,
            t_match=0.0,
            model=entities.Model(
                prior=0.0,
                m=numpy.ones((1, 3)),
                u=numpy.ones((1, 3)),
                iterations=0,
            ),
            compared=0,
            reduction=1.0,
            blocks=0,
            estimate=None,
            tier=qualification.Tier.UNVERIFIED,
        )
        quality = entities.Quality.grade(["a", "b", "c"], resolution, [])
        assert quality == entities.Quality(
            completeness=1.0,
            recall=1.0,
            interval=(0.0, 1.0),
            matches=0,
            pairs=0,
            spurious=0,
        )

    def test_measure_quality_matches_the_resolution_of_a_labelled_run(self):
        result = entities.Resolver(
            fields=SMALL_FIELDS,
            passes=SMALL_PASSES,
            labeler=self.small_labeler,
            reviewer="x",
            quota=2,
            seed=1,
        ).resolve(SMALL)
        pairs = entities.Blocking(passes=SMALL_PASSES).pairs(SMALL)[0]
        quality = entities.Quality.grade(SMALL_ENTITY, result, pairs)
        assert quality.completeness == 1.0
        assert quality.recall == 1.0
        assert quality.matches == 5
        assert quality.pairs == 5
        assert quality.spurious == 0
        assert quality.interval == pytest.approx((0.5655175352168251, 1.0))

    def test_the_prior_is_held_inside_the_floor_at_both_ends(self):
        agree = entities.Model.fit(numpy.full((6, 6), 2, dtype=numpy.int8))
        assert agree.prior == 1 - 1e-6
        disagree = entities.Model.fit(numpy.zeros((6, 5), dtype=numpy.int8))
        assert disagree.prior == pytest.approx(1e-6, rel=1e-6)

    @pytest.mark.parametrize(
        ("name", "levels", "tol", "iterations"),
        STOPPING_CASES,
        ids=[case[0] for case in STOPPING_CASES],
    )
    def test_every_kind_of_parameter_movement_holds_the_fit_open(
        self, name, levels, tol, iterations
    ):
        model = entities.Model.fit(
            numpy.array(levels, dtype=numpy.int8), tol=tol
        )
        assert model.iterations == iterations
