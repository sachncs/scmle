"""Hashes of detector code and corpora, the keys of detector certificates.

A certificate is keyed by the hash of the code it measured, so a code change
without re-certification leaves it stale. The hash is taken over source text
with comments, docstrings and blank lines removed.
"""

import ast
import dataclasses
import hashlib
import inspect
import io
import logging
import re
import textwrap
import tokenize
from typing import Any

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SHA256_HEX = re.compile(r"[0-9a-f]{64}")
DOCSTRING_OWNERS = (
    ast.Module,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """Python source text whose meaning, not its layout of notes, is hashed.

    Attributes:
        text: Python source for a function, class or module; a common
            indentation is removed before it is read.
    """

    text: str

    def documentation(self) -> set[int]:
        """Finds the lines occupied only by a docstring statement.

        Returns:
            The 1-based line numbers of every docstring that shares its lines
            with no other statement. Source that is not valid Python raises
            `SyntaxError`.
        """
        tree = ast.parse(textwrap.dedent(self.text))
        statements = [n for n in ast.walk(tree) if isinstance(n, ast.stmt)]
        lines: set[int] = set()
        for owner in ast.walk(tree):
            if not isinstance(owner, DOCSTRING_OWNERS) or not owner.body:
                continue
            first = owner.body[0]
            if not (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                continue
            span = range(first.lineno, (first.end_lineno or first.lineno) + 1)
            shared = any(
                other is not first and other.lineno in span
                for other in statements
            )
            if not shared:
                lines.update(span)
        return lines

    def digest(self) -> str:
        """SHA-256 of the text with comments, docstrings and blanks removed.

        The text itself is hashed, not a syntax tree, so the value does not
        depend on the Python version that computes it. Reformatting the code
        changes the hash, which is deliberate: any edit needs
        re-certification. Source that is not valid Python raises
        `SyntaxError`.

        Returns:
            64 lowercase hexadecimal characters.
        """
        dropped = self.documentation()
        text = textwrap.dedent(self.text)
        lines = text.splitlines()
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                row, column = token.start
                lines[row - 1] = lines[row - 1][:column]
        kept = [
            line.rstrip()
            for number, line in enumerate(lines, start=1)
            if line.strip() and number not in dropped
        ]
        return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Code:
    """Functions, classes or modules whose source a certificate is keyed by.

    Only the objects' own source is hashed, not what they call, so a
    detector's certificate must list every callable that affects its result.

    Attributes:
        objects: Objects whose source `inspect` can read; order matters.
    """

    objects: tuple[Any, ...]

    def digest(self) -> str:
        """Combined hash of the objects' source.

        Returns:
            64 lowercase hexadecimal characters; order matters.

        Raises:
            InputError: If no object is given.
        """
        if not self.objects:
            raise errors.InputError("code_hash needs at least one object")
        parts = [
            Source(text=inspect.getsource(item)).digest()
            for item in self.objects
        ]
        return hashlib.sha256("\n".join(parts).encode("ascii")).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Corpus:
    """The corpus files a certification run used, by their hashes.

    Attributes:
        parts: SHA-256 hex digests of the corpus files, in any order.
    """

    parts: tuple[str, ...]

    def digest(self) -> str:
        """Hashes the corpus file hashes, ignoring their order.

        Returns:
            64 lowercase hexadecimal characters.

        Raises:
            InputError: If no part is given or a part is not a SHA-256
                digest.
        """
        members = sorted(self.parts)
        if not members:
            raise errors.InputError("corpus_hash needs at least one part")
        for part in members:
            Sha(name="corpus part").require(part)
        return hashlib.sha256("\n".join(members).encode("ascii")).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sha:
    """A named value that must be a lowercase SHA-256 hex digest.

    Attributes:
        name: Name of the value, used in the error message.
    """

    name: str

    def require(self, value: Any) -> str:
        """Returns `value` if it is a lowercase SHA-256 hex digest.

        Args:
            value: The value to check.

        Returns:
            `value`, unchanged.

        Raises:
            InputError: If `value` is not a 64-character lowercase hex
                string.
        """
        if not isinstance(value, str) or not SHA256_HEX.fullmatch(value):
            logger.debug("refused a value that is not a SHA-256 digest")
            raise errors.InputError(
                f"{self.name} must be a 64-character lowercase SHA-256"
            )
        return value
