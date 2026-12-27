"""Unit tests of detector code hashing, imported by its full module name."""

import ast
import hashlib

import pytest

from scmle.assurance.detectors import hashing
from scmle.contracts import errors

DIGEST = "a" * 64


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_documentation_finds_docstring_lines_of_every_owner():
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


def test_a_docstring_sharing_its_line_is_kept():
    source = 'def f(): """doc"""; return 1\n'
    assert hashing.Source(text=source).documentation() == set()


def test_a_body_starting_with_code_has_no_docstring():
    assert hashing.Source(
        text="def f():\n    return 'a'\n"
    ).documentation() == (set())
    assert hashing.Source(text="def f():\n    3\n").documentation() == set()


def test_hash_source_drops_comments_docstrings_and_blanks():
    plain = "def f():\n    return 1"
    noisy = (
        "def f():  # a comment\n"
        '    """Docstring."""\n'
        "\n"
        "    # whole-line comment\n"
        "    return 1   \n"
    )
    assert hashing.Source(text=noisy).digest() == sha(plain)
    assert hashing.Source(text=plain).digest() == sha(plain)


def test_hash_source_dedents_and_sees_any_code_change():
    assert hashing.Source(text="    x = 1\n").digest() == sha("x = 1")
    assert (
        hashing.Source(text="x = 1\n").digest()
        != hashing.Source(text="x = 2\n").digest()
    )
    assert (
        hashing.Source(text="x = 1\n").digest()
        != hashing.Source(text="x  = 1\n").digest()
    )


def test_hash_source_refuses_invalid_python():
    with pytest.raises(SyntaxError):
        hashing.Source(text="def (:\n").digest()


def sample():
    return 1


def other():
    return 2


def test_code_hash_combines_the_source_hashes_in_order():
    first = hashing.Source(text="def sample():\n    return 1\n").digest()
    second = hashing.Source(text="def other():\n    return 2\n").digest()
    assert hashing.Code(objects=(sample,)).digest() == sha(first)
    assert hashing.Code(objects=(sample, other)).digest() == sha(
        f"{first}\n{second}"
    )
    assert (
        hashing.Code(objects=(other, sample)).digest()
        != hashing.Code(objects=(sample, other)).digest()
    )


def test_code_hash_needs_an_object():
    with pytest.raises(errors.InputError, match="needs at least one object"):
        hashing.Code(objects=()).digest()


def test_corpus_hash_ignores_order():
    a, b = "a" * 64, "b" * 64
    assert hashing.Corpus(parts=(b, a)).digest() == sha(f"{a}\n{b}")
    assert (
        hashing.Corpus(parts=(a, b)).digest()
        == hashing.Corpus(parts=(b, a)).digest()
    )


def test_corpus_hash_needs_digests():
    with pytest.raises(errors.InputError, match="needs at least one part"):
        hashing.Corpus(parts=()).digest()
    with pytest.raises(errors.InputError, match="corpus part must be"):
        hashing.Corpus(parts=("A" * 64,)).digest()


@pytest.mark.parametrize("bad", ["a" * 63, "a" * 65, "g" * 64, "A" * 64, 5])
def test_require_digest_refuses_anything_but_lowercase_sha256(bad):
    with pytest.raises(
        errors.InputError, match="x must be a 64-character lowercase SHA-256"
    ):
        hashing.Sha(name="x").require(bad)


def test_require_digest_returns_a_valid_digest():
    assert hashing.Sha(name="x").require(DIGEST) is DIGEST
    assert hashing.DOCSTRING_OWNERS[0] is ast.Module
