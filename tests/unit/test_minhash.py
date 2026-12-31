"""MinHash near-duplicates: the derived threshold, bands, pairs and rows."""

import math

import numpy
import pandas
import pytest

from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import minhash
from scmle.contracts import errors


class TestMinhash:
    """The minhash tests."""

    def test_the_threshold_follows_the_edit_bound(self):
        assert minhash.Shingling().similarity() == pytest.approx(
            0.9 / 1.1, rel=1e-15
        )
        assert minhash.Shingling(width=1).similarity(0.1) == pytest.approx(
            0.9 / 1.1, rel=1e-15
        )
        assert minhash.Shingling().similarity(0.0) == 1.0
        for edits, width in ((0.2, 5), (-0.1, 5), (0.01, 0), (0.01, 1.5)):
            with pytest.raises(errors.InputError):
                minhash.Shingling(width=width).similarity(edits)

    def test_the_bands_are_the_tallest_that_reach_the_miss_rate(self):
        bands = minhash.Bands(threshold=minhash.Shingling().similarity())
        assert (bands.rows, bands.count) == (8, 14)
        assert bands.rows * bands.count <= minhash.PERMUTATIONS
        assert bands.chance(bands.threshold) >= 1 - minhash.MISS
        taller = 1 - (1 - bands.threshold**9) ** (minhash.PERMUTATIONS // 9)
        assert taller < 1 - minhash.MISS
        assert minhash.Bands(threshold=1.0).layout() == (
            minhash.PERMUTATIONS,
            1,
        )
        for changes in ({"threshold": 0.0}, {"miss": 1.0}, {"cap": 1.5}):
            with pytest.raises(errors.InputError):
                minhash.Bands(**({"threshold": 0.8} | changes))
        with pytest.raises(errors.InputError, match="no banding"):
            minhash.Bands(threshold=0.05, miss=0.001, cap=4)

    def test_shingles_fold_case_and_space(self):
        assert minhash.Shingling(width=3).shingles("Ab  CdE") == {
            "ab ",
            "b c",
            " cd",
            "cde",
        }
        assert minhash.Shingling(width=3).shingles("ab") == {"ab"}
        assert minhash.Shingling(width=3).shingles("   ") == frozenset()

    def test_tokens_round_floats_and_mark_missing(self):
        frame = pandas.DataFrame({"a": [1.0000001, numpy.nan], "b": ["x", "y"]})
        assert minhash.Shingling.tokens(frame) == [
            {"a\x1f1.0", "b\x1fx"},
            {"a\x1f<missing>", "b\x1fy"},
        ]
        assert minhash.Shingling.tokens(frame[[]]) == [frozenset(), frozenset()]

    def test_jaccard_is_exact(self):
        assert minhash.Bands.jaccard(frozenset("abc"), frozenset("bcd")) == 0.5
        assert minhash.Bands.jaccard(frozenset(), frozenset()) == 0.0

    def test_signatures_are_seeded_and_ignore_empty_sets(self):
        sets = [frozenset({"a", "b"}), frozenset()]
        first = minhash.Hasher().signatures(sets, 16)
        assert (first == minhash.Hasher().signatures(sets, 16)).all()
        assert (first[1] == minhash.PRIME).all()
        assert (first[0] < minhash.PRIME).all()
        assert not (first == minhash.Hasher(seed=1).signatures(sets, 16)).all()

    def test_pairs_are_verified_and_identical_sets_pair_at_one(self):
        text = "the quick brown fox jumps over the lazy dog " * 4
        sets = [
            minhash.Shingling().shingles(text),
            minhash.Shingling().shingles(
                "an unrelated sentence about something else"
            ),
            minhash.Shingling().shingles(text.replace("lazy", "hazy", 1)),
            minhash.Shingling().shingles(text),
            frozenset(),
            frozenset(),
        ]
        found = minhash.Bands().pairs(sets)
        assert [(i, j) for i, j, value in found] == [(0, 2), (0, 3), (2, 3)]
        assert found[1][2] == 1.0
        assert all(
            value >= minhash.Shingling().similarity() for i, j, value in found
        )
        assert minhash.Bands().flags(sets).tolist() == [
            False, False, True, True, False, False,
        ]  # fmt: skip

    def test_rows_with_near_copied_text_are_near_duplicates(self):
        review = (
            "this blender is loud but it crushes ice in seconds, recommended"
        )
        frame = pandas.DataFrame(
            {
                "text": [review, "a different review entirely, nothing alike",
                         review.replace("loud", "lowd"), review + "!"],
                "stars": [4.0, 4.0, 4.0, 1.0],
            }
        )  # fmt: skip
        flags = duplicates.Detector().resemble(frame, ["text", "stars"])
        assert flags.tolist() == [False, False, True, False]
        report = duplicates.Detector().assess(frame)
        assert (report.exact_extra, report.near, report.similar) == (0, 0, 1)
        assert report.similarity == duplicates.DEFAULT_SIMILARITY
        assert duplicates.Detector().flag(frame).tolist() == [
            False, False, True, False,
        ]  # fmt: skip
        text = frame[["text"]]
        assert duplicates.Detector().resemble(text, ["text"]).tolist() == [
            False, False, True, True,
        ]  # fmt: skip
        with pytest.raises(errors.InputError):
            duplicates.Detector(similarity=0.0).resemble(frame, ["text"])
        with pytest.raises(errors.InputError):
            duplicates.Detector(cut=math.inf).resemble(frame, ["text"])

    def test_missing_text_reads_as_nan_and_still_pairs(self):
        review = (
            "this blender is loud but it crushes ice in seconds, recommended"
        )
        frame = pandas.DataFrame(
            {
                "text": [review, review.replace("loud", "lowd"), None],
                "note": [numpy.nan, numpy.nan, "only one note"],
            },
            dtype=object,
        )
        flags = duplicates.Detector().resemble(frame, ["text", "note"])
        assert flags.tolist() == [False, True, False]

    def test_numeric_only_tables_have_no_text_pass(self):
        frame = pandas.DataFrame({"a": [1.0, 1.0, 2.0]})
        assert not duplicates.Detector().resemble(frame, ["a"]).any()
