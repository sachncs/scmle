"""Unit tests of detector code hashing, imported by its full module name."""

import ast
import hashlib

import pytest

from scmle.assurance.detectors import hashing
from scmle.contracts import errors

DIGEST = "a" * 64


class TestUnitDetectorhashing:
    """The unit detectorhashing tests."""

    @staticmethod
    def sha(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def test_documentation_finds_docstring_lines_of_every_owner(self):
        source = (
            '"""Module."""\n'
            "def f():\n"
            '    """Two\n'
            '    lines."""\n'
            "    return 1\n"
            "class C:\n"
            '    """Class."""\n'
            "x = 'not a docstring'\n"
        )
        assert hashing.Source(text=source).documentation() == {1, 3, 4, 7}

    def test_a_docstring_sharing_its_line_is_kept(self):
        source = 'def f(): """doc"""; return 1\n'
        assert hashing.Source(text=source).documentation() == set()

    def test_a_body_starting_with_code_has_no_docstring(self):
        assert hashing.Source(
            text="def f():\n    return 'a'\n"
        ).documentation() == (set())
        assert hashing.Source(text="def f():\n    3\n").documentation() == set()

    def test_hash_source_drops_comments_docstrings_and_blanks(self):
        plain = "def f():\n    return 1"
        noisy = (
            "def f():  # a comment\n"
            '    """Docstring."""\n'
            "\n"
            "    # whole-line comment\n"
            "    return 1   \n"
        )
        assert hashing.Source(text=noisy).digest() == self.sha(plain)
        assert hashing.Source(text=plain).digest() == self.sha(plain)

    def test_hash_source_dedents_and_sees_any_code_change(self):
        assert hashing.Source(text="    x = 1\n").digest() == self.sha("x = 1")
        assert (
            hashing.Source(text="x = 1\n").digest()
            != hashing.Source(text="x = 2\n").digest()
        )
        assert (
            hashing.Source(text="x = 1\n").digest()
            != hashing.Source(text="x  = 1\n").digest()
        )

    def test_hash_source_refuses_invalid_python(self):
        with pytest.raises(SyntaxError):
            hashing.Source(text="def (:\n").digest()

    @staticmethod
    def sample():
        return 1

    @staticmethod
    def other():
        return 2

    def test_code_hash_combines_the_source_hashes_in_order(self):
        first = hashing.Source(
            text="@staticmethod\ndef sample():\n    return 1\n"
        ).digest()
        second = hashing.Source(
            text="@staticmethod\ndef other():\n    return 2\n"
        ).digest()
        assert hashing.Code(objects=(self.sample,)).digest() == self.sha(first)
        assert hashing.Code(
            objects=(self.sample, self.other)
        ).digest() == self.sha(f"{first}\n{second}")
        assert (
            hashing.Code(objects=(self.other, self.sample)).digest()
            != hashing.Code(objects=(self.sample, self.other)).digest()
        )

    def test_code_hash_needs_an_object(self):
        with pytest.raises(
            errors.InputError, match="needs at least one object"
        ):
            hashing.Code(objects=()).digest()

    def test_corpus_hash_ignores_order(self):
        a, b = "a" * 64, "b" * 64
        assert hashing.Corpus(parts=(b, a)).digest() == self.sha(f"{a}\n{b}")
        assert (
            hashing.Corpus(parts=(a, b)).digest()
            == hashing.Corpus(parts=(b, a)).digest()
        )

    def test_corpus_hash_needs_digests(self):
        with pytest.raises(errors.InputError, match="needs at least one part"):
            hashing.Corpus(parts=()).digest()
        with pytest.raises(errors.InputError, match="corpus part must be"):
            hashing.Corpus(parts=("A" * 64,)).digest()

    @pytest.mark.parametrize("bad", ["a" * 63, "a" * 65, "g" * 64, "A" * 64, 5])
    def test_require_digest_refuses_anything_but_lowercase_sha256(self, bad):
        with pytest.raises(
            errors.InputError,
            match="x must be a 64-character lowercase SHA-256",
        ):
            hashing.Sha(name="x").require(bad)

    def test_require_digest_returns_a_valid_digest(self):
        assert hashing.Sha(name="x").require(DIGEST) is DIGEST
        assert hashing.DOCSTRING_OWNERS[0] is ast.Module
