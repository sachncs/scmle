"""Binds a certificate to the code it measured, and only that (task 0.2).

`Trace.digest` hashes the source of the entry functions or classes and of
every function, class and module constant of the package they reach by name.
A change on that path, a helper or a threshold, changes the digest; a change
elsewhere in the same module does not, so a module can be refactored without
staling a certificate for code the certificate did not measure.
"""

import ast
from collections.abc import Mapping
import dataclasses
import enum
import hashlib
import inspect
import logging
import textwrap
from typing import Any

from scmle.assurance.detectors import hashing
from scmle.contracts import errors

logger = logging.getLogger(__name__)

CONSTANTS = (int, float, str, bool, bytes, tuple, frozenset, enum.Enum)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trace:
    """Follows the code of one package that a result reaches, and hashes it.

    Attributes:
        package: Top-level package whose functions and classes are followed;
            code outside it ends the walk.
        constants: Value types whose text is hashed as a module constant.
    """

    package: str = "scmle"
    constants: tuple[type, ...] = CONSTANTS

    def steady(self, value: Any, seen: frozenset[int] = frozenset()) -> bool:
        """Whether a module value is a constant whose text can be hashed.

        Numbers, text, enums and None qualify, and so do tuples, frozen
        sets, lists, mappings and dataclass instances (such as a settings
        object) whose every member, key and field qualifies in turn. A
        container of live objects (modules, functions, classes, instances,
        as in `sys.modules`) does not: its text names memory addresses or
        changes with what a process has imported, so hashing it would make
        a certificate key differ between processes.

        Args:
            value: The module value.
            seen: Identities of the containers already being checked, so a
                container that holds itself ends the walk.

        Returns:
            True when the value's text is hashed as a constant.
        """
        if id(value) in seen:
            return True
        inner = seen | {id(value)}
        if isinstance(value, Mapping):
            return all(
                self.steady(k, inner) and self.steady(v, inner)
                for k, v in value.items()
            )
        if isinstance(value, tuple | list | frozenset):
            return all(self.steady(e, inner) for e in value)
        if value is None or isinstance(value, self.constants):
            return True
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return all(
                self.steady(getattr(value, f.name), inner)
                for f in dataclasses.fields(value)
            )
        return False

    def members(self, value: Any) -> list[Any]:
        """The package functions and classes a container holds directly.

        A registry (a mapping from kind to subclass) is not a constant, but
        the code it dispatches to is on the path, so its package members are
        followed instead of its text being hashed.

        Args:
            value: Any object.

        Returns:
            The package code among the keys and values of a mapping or the
            items of a tuple, list or frozen set; empty for anything else.
        """
        if isinstance(value, Mapping):
            items = [*value.keys(), *value.values()]
        elif isinstance(value, tuple | list | frozenset):
            items = list(value)
        else:
            return []
        return [e for e in items if self.owned(e)]

    def owned(self, value: Any) -> bool:
        """Whether a function or class is defined inside the package.

        Args:
            value: Any object.

        Returns:
            True for a function or class whose module is in the package.
        """
        module = getattr(value, "__module__", "") or ""
        return (inspect.isfunction(value) or inspect.isclass(value)) and (
            module == self.package or module.startswith(self.package + ".")
        )

    @staticmethod
    def references(tree: ast.AST) -> set[tuple[str, ...]]:
        """Every dotted name a piece of source reads from its module.

        Names the source binds itself (assignments, parameters, loop and
        comprehension targets, class fields) are left out, so a local that
        shares a module function's name does not pull that function in.

        Args:
            tree: Parsed source of a function or class.

        Returns:
            The names, as tuples of their dotted parts.
        """
        bound = {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
        }
        bound |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
        found: set[tuple[str, ...]] = set()
        for node in ast.walk(tree):
            parts: list[str] = []
            current = node
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if not isinstance(current, ast.Name):
                continue
            if current.id in bound or not isinstance(current.ctx, ast.Load):
                continue
            if parts or isinstance(node, ast.Name):
                found.add((current.id, *reversed(parts)))
        return found

    def resolve(
        self, scope: Mapping[str, Any], dotted: tuple[str, ...]
    ) -> list[Any]:
        """The objects a dotted name passes through, modules left out.

        Attributes are followed only through modules and package classes,
        so `module.Class.MEMBER` yields the class and the member, and an
        attribute of anything else (an instance, a library object) ends the
        walk.

        Args:
            scope: The module namespace the name is read in.
            dotted: The name's parts.

        Returns:
            The objects reached, in order.
        """
        reached = []
        value = scope.get(dotted[0])
        for name in dotted[1:]:
            if not (inspect.ismodule(value) or self.owned(value)):
                break
            if not inspect.ismodule(value):
                reached.append(value)
            value = getattr(value, name, None)
        if not inspect.ismodule(value):
            reached.append(value)
        return reached

    def digest(self, *entries: Any) -> str:
        """Hash of the code a result depends on: the entries and all they reach.

        Starting from the entry functions or classes, every function or
        class of the package that their source reads by name (through
        attributes too) is followed, and every module constant they read is
        included by its text. So a change to anything on the path from the
        entries, a helper or a threshold, changes the hash, and a change
        elsewhere in the same module does not. This is what lets a module be
        refactored without staling a certificate for code it did not measure
        (register task 0.2).

        Args:
            *entries: Functions or classes of the package, or constants the
                result depends on that the code does not read itself (such
                as the settings a harness passes in), included by their text.

        Returns:
            64 lowercase hexadecimal characters.

        Raises:
            InputError: If no entry is given, or an entry is neither package
                code nor a constant (a `ValueError`).
        """
        unwrapped = [inspect.unwrap(e) if callable(e) else e for e in entries]
        if not unwrapped or not all(
            self.owned(e) or self.steady(e) for e in unwrapped
        ):
            logger.debug(
                "trace refused %d entries outside package %s",
                len(unwrapped),
                self.package,
            )
            raise errors.InputError(
                "digest needs entries of package code or constants"
            )
        queue = [e for e in unwrapped if self.owned(e)]
        parts = {
            f"entry:{index}": repr(e)
            for index, e in enumerate(unwrapped)
            if not self.owned(e)
        }
        while queue:
            item = queue.pop()
            key = f"{item.__module__}.{item.__qualname__}"
            if key in parts:
                continue
            source = textwrap.dedent(inspect.getsource(item))
            parts[key] = hashing.Source(text=source).digest()
            scope = vars(inspect.getmodule(item))
            for dotted in sorted(self.references(ast.parse(source))):
                for value in self.resolve(scope, dotted):
                    target = inspect.unwrap(value) if callable(value) else value
                    if self.owned(target):
                        queue.append(target)
                    elif self.steady(target):
                        name = ".".join(dotted)
                        parts[f"{item.__module__}:{name}"] = repr(target)
                    else:
                        queue.extend(self.members(target))
        logger.debug("trace hashed %d parts", len(parts))
        text = "\n".join(f"{k}={v}" for k, v in sorted(parts.items()))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
