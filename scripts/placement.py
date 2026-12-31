"""Places a test module's definitions into classes, for `restyle.py`.

`Survey` reads what a module defines and where each module-level function
is referenced (at import time or at run time, from which class);
`Placement` decides the class each one joins and where new classes go, and
`Layout` builds the new module body. `restyle.py` holds the command line.
"""

import collections
import dataclasses
import itertools
import logging
import pathlib
import re

import libcst
from libcst import matchers
from libcst import metadata

logger = logging.getLogger(__name__)

MODULE = "<module>"
COMPREHENSIONS = (
    libcst.ListComp,
    libcst.SetComp,
    libcst.DictComp,
    libcst.GeneratorExp,
)


class RefusalError(Exception):
    """A module the codemod cannot restyle safely; it is left unchanged."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Member:
    """A module-level definition the codemod moves.

    Attributes:
        name: The function's name.
        kind: `test`, `fixture`, `helper` or `hook` (a conftest fixture or
            `pytest_*` hook, which stays at module level).
        index: Its statement's position in the module body.
        node: The definition.
        requests: The fixture names its parameters request.
        alias: The name a fixture is requested by (its `name=` or own name).
        autouse: Whether a fixture is autouse.
    """

    name: str
    kind: str
    index: int
    node: libcst.FunctionDef
    requests: frozenset[str]
    alias: str
    autouse: bool


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Site:
    """One reference to a moved definition.

    Attributes:
        node: The referencing `Name`.
        target: The referenced definition's name.
        runtime: Whether it runs inside a function body (else at import).
        holder: For a runtime reference, the moved definition whose body
            holds it, or the existing class whose method does, or `MODULE`.
        member: Whether `holder` names a moved definition.
        instance: Whether the holding method has `self`.
        place: For an import-time reference, the class whose body evaluates
            it, or `MODULE` when module-level code (or a hidden scope) does.
        index: The statement position the reference is evaluated in.
    """

    node: libcst.Name
    target: str
    runtime: bool
    holder: str
    member: bool
    instance: bool
    place: str
    index: int


class Survey:
    """What one module defines and where it refers to its definitions.

    Attributes:
        path: The file.
        wrapper: The module with its metadata.
        members: The module-level functions, by name.
        classes: The module-level classes, by name, with their positions.
        sites: Every reference to a moved definition.
        bindings: The first statement binding each other module-level name.
        test: Whether the file is a test module (`test_*.py`).
        conftest: Whether the file is a `conftest.py`.
        stem: The file stem without its `test_` prefix, in CapWords.
    """

    def __init__(self, path: pathlib.Path, text: str) -> None:
        """Parses and surveys a module.

        Args:
            path: The file.
            text: Its source.
        """
        self.path = path
        self.wrapper = metadata.MetadataWrapper(libcst.parse_module(text))
        self.test = path.name.startswith("test_")
        self.conftest = path.name == "conftest.py"
        words = path.stem.removeprefix("test_").split("_")
        self.stem = "".join(word[:1].upper() + word[1:] for word in words)
        body = self.wrapper.module.body
        self.parents = self.wrapper.resolve(metadata.ParentNodeProvider)
        self.top = {id(node): index for index, node in enumerate(body)}
        self.classes = {
            node.name.value: index
            for index, node in enumerate(body)
            if isinstance(node, libcst.ClassDef)
        }
        self.members = {
            node.name.value: self.member(node, index)
            for index, node in enumerate(body)
            if isinstance(node, libcst.FunctionDef)
        }
        scopes = self.wrapper.resolve(metadata.ScopeProvider)
        world = scopes[self.wrapper.module]
        self.bindings: dict[str, int] = {}
        self.sites: list[Site] = []
        for assignment in world.assignments:
            name = assignment.name
            node = getattr(assignment, "node", None)
            if name in self.members and node is self.members[name].node:
                self.sites += [
                    self.site(access.node, name)
                    for access in assignment.references
                    if isinstance(access.node, libcst.Name)
                ]
            elif node is not None:
                index = self.position(node)
                self.bindings[name] = min(self.bindings.get(name, index), index)

    @staticmethod
    def last(expression: libcst.BaseExpression) -> str:
        """The last dotted part of a decorator's callee."""
        if isinstance(expression, libcst.Call):
            expression = expression.func
        if isinstance(expression, libcst.Attribute):
            return expression.attr.value
        return expression.value if isinstance(expression, libcst.Name) else ""

    def member(self, node: libcst.FunctionDef, index: int) -> Member:
        """Classifies one module-level function.

        Args:
            node: The definition.
            index: Its position in the module body.

        Returns:
            The member, with its kind, requests and fixture settings.
        """
        name = node.name.value
        fixture = next(
            (
                decorator.decorator
                for decorator in node.decorators
                if self.last(decorator.decorator) == "fixture"
            ),
            None,
        )
        alias, autouse = name, False
        if isinstance(fixture, libcst.Call):
            for argument in fixture.args:
                keyword = argument.keyword.value if argument.keyword else ""
                if keyword == "name" and isinstance(
                    argument.value, libcst.SimpleString
                ):
                    alias = str(argument.value.evaluated_value)
                if keyword == "autouse":
                    autouse = matchers.matches(argument.value, matchers.Name())
                    autouse = autouse and argument.value.value == "True"
        kind = "helper"
        if fixture is not None:
            kind = "hook" if self.conftest else "fixture"
        elif self.conftest and name.startswith("pytest_"):
            kind = "hook"
        elif self.test and name.startswith("test"):
            kind = "test"
        parameters = node.params
        requests = frozenset(
            parameter.name.value
            for parameter in (
                *parameters.posonly_params,
                *parameters.params,
                *parameters.kwonly_params,
            )
        ) | frozenset(self.spelled(node))
        return Member(
            name=name,
            kind=kind,
            index=index,
            node=node,
            requests=requests,
            alias=alias,
            autouse=autouse,
        )

    def position(self, node: libcst.CSTNode) -> int:
        """The position of the module statement holding a node."""
        while id(node) not in self.top:
            node = self.parents[node]
        return self.top[id(node)]

    def site(self, node: libcst.Name, target: str) -> Site:
        """Classifies one reference: when it runs and what holds it.

        Args:
            node: The referencing name.
            target: The referenced definition.

        Returns:
            The site.
        """
        path = [node]
        while id(path[-1]) not in self.top:
            path.append(self.parents[path[-1]])
        runtime = hidden = False
        for child, parent in itertools.pairwise(path):
            body = isinstance(parent, libcst.FunctionDef | libcst.Lambda)
            runtime = runtime or (body and child is parent.body)
            hidden = hidden or (
                isinstance(parent, COMPREHENSIONS)
                and child is not parent.for_in
            )
            hidden = hidden or (
                isinstance(parent, libcst.CompFor) and child is not parent.iter
            )
        holder, member, instance, place = self.hold(path, runtime or hidden)
        return Site(
            node=node,
            target=target,
            runtime=runtime,
            holder=holder,
            member=member,
            instance=instance,
            place=place,
            index=self.top[id(path[-1])],
        )

    def hold(
        self, path: list[libcst.CSTNode], deferred: bool
    ) -> tuple[str, bool, bool, str]:
        """What holds a reference, from its path up to the module statement.

        Args:
            path: The reference, then each enclosing node up to the module
                statement holding it.
            deferred: Whether the reference runs in a function body or sits
                in a scope that cannot see a class body (a comprehension).

        Returns:
            The run-time holder (a moved definition, an existing class or
            `MODULE`), whether it is a moved definition, whether its method
            has `self`, and the class whose body evaluates the reference at
            import time (`MODULE` when none does).
        """
        statement, *inner = reversed(path)
        block, item, body = [*inner, None, None, None][:3]
        if isinstance(statement, libcst.FunctionDef):
            name = statement.name.value
            if block is statement.body:
                kind = self.members[name].kind
                return name, True, kind in {"test", "fixture"}, MODULE
            return MODULE, False, False, MODULE if deferred else name
        if isinstance(statement, libcst.ClassDef) and block is statement.body:
            name = statement.name.value
            if isinstance(item, libcst.FunctionDef) and body is item.body:
                return name, False, self.instance(item), MODULE
            return MODULE, False, False, MODULE if deferred else name
        return MODULE, False, False, MODULE

    def instance(self, node: libcst.FunctionDef) -> bool:
        """Whether a method takes `self` (not a static or class method)."""
        names = {self.last(item.decorator) for item in node.decorators}
        first = node.params.params[0].name.value if node.params.params else ""
        return first == "self" and not names & {"staticmethod", "classmethod"}

    def requested(self) -> dict[str, set[str]]:
        """The fixture names each existing test class requests.

        Returns:
            Per test class, the parameters of its tests and fixtures and
            the names its `usefixtures` marks and `getfixturevalue` calls
            spell.
        """
        found: dict[str, set[str]] = {}
        for node in self.wrapper.module.body:
            if not isinstance(node, libcst.ClassDef):
                continue
            if not node.name.value.startswith("Test"):
                continue
            names = found.setdefault(node.name.value, set())
            for function in node.body.body:
                if isinstance(function, libcst.FunctionDef):
                    names.update(
                        parameter.name.value
                        for parameter in function.params.params
                    )
            names.update(self.spelled(node))
        return found

    @staticmethod
    def spelled(node: libcst.CSTNode) -> set[str]:
        """Fixture names a node spells in `usefixtures` or a fixture lookup."""
        names = set()
        pattern = matchers.Call(
            func=matchers.Attribute(attr=matchers.Name("usefixtures"))
            | matchers.Attribute(attr=matchers.Name("getfixturevalue"))
        )
        for call in matchers.findall(node, pattern):
            if not isinstance(call, libcst.Call):
                continue
            names.update(
                str(argument.value.evaluated_value)
                for argument in call.args
                if isinstance(argument.value, libcst.SimpleString)
            )
        return names

    def deferred(self, node: libcst.FunctionDef) -> set[str]:
        """The names a definition reads when it is defined.

        Args:
            node: The definition.

        Returns:
            Every name in its decorators, defaults and annotations.
        """
        parts: list[libcst.CSTNode] = [
            item.decorator for item in node.decorators
        ]
        parameters = node.params
        for parameter in (
            *parameters.posonly_params,
            *parameters.params,
            *parameters.kwonly_params,
        ):
            parts += [parameter.default, parameter.annotation]
        parts.append(node.returns)
        return {
            name.value
            for part in parts
            if part is not None
            for name in matchers.findall(part, matchers.Name())
            if isinstance(name, libcst.Name)
        }


class Placement:
    """Decides the class each moved definition joins and where classes go.

    Attributes:
        survey: The module.
        target: The test class for module-level tests (`""` when none).
        shared: The shared class's name.
        merged: Whether `target` is a class the module already has.
        owners: The class each moved definition joins, by name.
        inherits: The test classes that inherit the shared class.
        anchors: The statement each new class follows, by class name.
    """

    def __init__(self, survey: Survey, external: set[str]) -> None:
        """Places one module's definitions.

        Args:
            survey: The module.
            external: Helper names other files refer to.

        Raises:
            RefusalError: The module cannot be placed safely.
        """
        self.survey = survey
        self.external = external
        moved = [m for m in survey.members.values() if m.kind != "hook"]
        self.moved = {member.name: member for member in moved}
        taken = set(survey.bindings) | set(survey.classes)
        tests = [member for member in moved if member.kind == "test"]
        self.target = f"Test{survey.stem}" if tests else ""
        if self.target in survey.bindings:
            raise RefusalError(f"{self.target} is already a name")
        self.merged = self.target in survey.classes
        self.shared = survey.stem
        if survey.test and self.shared in taken:
            self.shared = f"{survey.stem}Support"
        if self.shared in taken:
            raise RefusalError(f"the shared class name {self.shared} is taken")
        self.tests = [
            name
            for name in survey.classes
            if survey.test and name.startswith("Test")
        ]
        if self.target and not self.merged:
            self.tests.append(self.target)
        self.requested = survey.requested()
        self.wide = {
            name
            for node in survey.wrapper.module.body
            if not isinstance(node, libcst.FunctionDef | libcst.ClassDef)
            for name in survey.spelled(node)
        }
        self.owners: dict[str, str] = {}
        self.tokens: dict[str, set[str]] = {}
        self.inherits: set[str] = set()
        self.anchors: dict[str, int] = {}
        self.resolve()
        self.anchor()

    def choose(self, tokens: set[str]) -> str:
        """The owner a set of using classes gives a definition."""
        if not tokens:
            return self.target or self.shared
        if len(tokens) == 1 and MODULE not in tokens:
            return next(iter(tokens))
        return self.shared

    def token(self, name: str, member: bool) -> str | None:
        """The class a holder stands for, `None` while it is unplaced."""
        if member:
            if self.survey.members[name].kind == "hook":
                return MODULE
            return self.owners.get(name)
        return name if name in self.tests else MODULE

    def requesters(self, member: Member) -> set[str]:
        """The classes whose tests and fixtures request a fixture."""
        found = {
            name
            for name, names in self.requested.items()
            if member.alias in names
        }
        found |= {
            self.token(other.name, member=True) or ""
            for other in self.survey.members.values()
            if other.name != member.name
            and member.alias in other.requests
            and other.kind in {"test", "fixture", "hook"}
        }
        if member.autouse or member.alias in self.wide:
            found |= set(self.tests)
        return found

    def users(self, member: Member) -> set[str]:
        """The classes that use a moved definition, as far as now known."""
        found = self.requesters(member) if member.kind == "fixture" else set()
        for site in self.survey.sites:
            if site.target != member.name or site.holder == member.name:
                continue
            if site.runtime:
                found.add(self.token(site.holder, site.member) or "")
            elif site.place in self.survey.members:
                found.add(self.token(site.place, member=True) or "")
            else:
                found.add(self.token(site.place, member=False) or "")
        if member.kind == "helper" and member.name in self.external:
            found.add(MODULE)
        return found - {""}

    def resolve(self) -> None:
        """Assigns every moved definition its class, to a fixed point."""
        for member in self.moved.values():
            if member.kind == "test":
                self.owners[member.name] = self.target
            named = any(
                site.target == member.name for site in self.survey.sites
            )
            if member.kind != "helper" and named:
                raise RefusalError(
                    f"{member.name} is a {member.kind} referenced as a name"
                )
        for ignored in range(len(self.moved) + 2):
            before = dict(self.owners)
            for member in self.moved.values():
                if member.kind != "test":
                    self.tokens[member.name] = self.users(member)
                    self.owners[member.name] = self.choose(
                        self.tokens[member.name]
                    )
            if before == self.owners:
                break
        for member in self.moved.values():
            if (
                member.kind == "fixture"
                and self.owners[member.name] == self.shared
            ):
                self.inherits |= self.tokens[member.name] - {
                    self.shared,
                    MODULE,
                }

    def contents(self, owner: str) -> list[Member]:
        """The moved definitions joining a class, in module order."""
        return sorted(
            (m for m in self.moved.values() if self.owners[m.name] == owner),
            key=lambda member: member.index,
        )

    def needs(self, owner: str) -> tuple[int, bool]:
        """What a class's definitions read when they are defined.

        Args:
            owner: The class.

        Returns:
            The last statement binding a module name they read, and whether
            they read the shared class.
        """
        last, shared = -1, owner in self.inherits
        for member in self.contents(owner):
            for name in self.survey.deferred(member.node):
                if name in self.moved:
                    shared = shared or self.owners[name] != owner
                elif name in self.survey.bindings:
                    last = max(last, self.survey.bindings[name])
        return last, shared and owner != self.shared

    def demands(self) -> list[int]:
        """The statements the shared class must be defined before."""
        found = []
        for site in self.survey.sites:
            owner = self.owners.get(site.target)
            if owner != self.shared or site.runtime:
                continue
            place = site.place
            if place in self.moved:
                place = self.owners[place]
            if place == self.shared or (
                place == self.target and not self.merged
            ):
                continue
            found.append(self.survey.classes.get(place, site.index))
        for name, index in self.survey.classes.items():
            if name in self.inherits or self.needs(name)[1]:
                found.append(index)
        return found

    def anchor(self) -> None:
        """Places the new classes after what they read, before their users.

        Raises:
            RefusalError: A class would read a name defined after it, or be used
                before it.
        """
        for name, index in self.survey.classes.items():
            if self.contents(name) and self.needs(name)[0] >= index:
                raise RefusalError(f"{name} would read a name defined after it")
        start = -1
        members = self.contents(self.shared)
        if members:
            last = self.needs(self.shared)[0]
            limit = min(self.demands(), default=len(self.survey.top))
            start = max(members[0].index - 1, last)
            if start >= limit:
                start = last
            if start >= limit:
                raise RefusalError("the shared class cannot precede its users")
            self.anchors[self.shared] = start
        members = self.contents(self.target) if self.target else []
        if members and not self.merged:
            last, shared = self.needs(self.target)
            self.anchors[self.target] = max(
                members[-1].index, last, start if shared else -1
            )

    def reference(self, site: Site) -> libcst.BaseExpression | None:
        """The expression a reference becomes, `None` to keep the name."""
        owner = self.owners.get(site.target)
        if owner is None:
            return None
        if site.runtime:
            holder = site.holder
            if site.member:
                holder = self.owners.get(site.holder, MODULE)
            inherited = owner == self.shared and holder in self.inherits
            if site.instance and (holder == owner or inherited):
                return libcst.Attribute(
                    value=libcst.Name("self"), attr=libcst.Name(site.target)
                )
        else:
            place = self.owners.get(site.place, site.place)
            if place == owner:
                return None
        return libcst.Attribute(
            value=libcst.Name(owner), attr=libcst.Name(site.target)
        )


class Layout:
    """Builds a placed module's new body: its classes and methods.

    Attributes:
        placement: Where each definition goes.
    """

    def __init__(self, placement: Placement) -> None:
        """Keeps the placement.

        Args:
            placement: Where each definition goes.
        """
        self.placement = placement

    @staticmethod
    def method(node: libcst.FunctionDef, kind: str) -> libcst.FunctionDef:
        """A module-level function as a method: static, or taking `self`.

        Args:
            node: The function.
            kind: Its member kind; a helper becomes a `@staticmethod`.

        Returns:
            The method.
        """
        if kind == "helper":
            static = libcst.Decorator(decorator=libcst.Name("staticmethod"))
            return node.with_changes(decorators=[static, *node.decorators])
        me = libcst.Param(name=libcst.Name("self"))
        parameters = node.params
        if parameters.posonly_params:
            parameters = parameters.with_changes(
                posonly_params=[me, *parameters.posonly_params]
            )
        else:
            parameters = parameters.with_changes(
                params=[me, *parameters.params]
            )
        return node.with_changes(params=parameters)

    def docstring(self, name: str) -> libcst.SimpleStatementLine:
        """The docstring line of a new class."""
        survey = self.placement.survey
        words = " ".join(
            re.findall(r"[A-Z][a-z0-9]*|[0-9]+|[a-z]+", survey.stem)
        ).lower()
        if name == self.placement.target:
            text = f"The {words} tests."
        elif survey.test:
            text = f"Fixtures and helpers the {words} tests share."
        else:
            text = f"The {words} helpers."
        string = libcst.SimpleString(f'"""{text}"""')
        return libcst.SimpleStatementLine(body=[libcst.Expr(value=string)])

    def base(self, node: libcst.ClassDef) -> libcst.ClassDef:
        """A class with the shared class as its first base."""
        shared = libcst.Name(self.placement.shared)
        if not node.bases:
            return node.with_changes(bases=[libcst.Arg(value=shared)])
        comma = libcst.Comma(whitespace_after=libcst.SimpleWhitespace(" "))
        first = libcst.Arg(value=shared, comma=comma)
        return node.with_changes(bases=[first, *node.bases])

    def extend(
        self, node: libcst.ClassDef, methods: list[libcst.FunctionDef]
    ) -> libcst.ClassDef:
        """An existing class with moved methods and, if due, the shared base.

        Fixtures and helpers go first, after the docstring, so the class
        body defines them before anything in it reads them; tests go last.

        Args:
            node: The class.
            methods: The moved methods, in module order.

        Returns:
            The class.
        """
        if node.name.value in self.placement.inherits:
            node = self.base(node)
        if not methods:
            return node
        body = list(node.body.body)
        first = body[0] if body else None
        documented = isinstance(first, libcst.SimpleStatementLine) and (
            matchers.matches(
                first,
                matchers.SimpleStatementLine(
                    body=[
                        matchers.Expr(
                            value=matchers.SimpleString()
                            | matchers.ConcatenatedString()
                        )
                    ]
                ),
            )
        )
        start = 1 if documented else 0
        tests = [m for m in methods if not self.static(m)]
        tests = [m for m in tests if m.name.value.startswith("test")]
        rest = [m for m in methods if m not in tests]
        body = [*body[:start], *rest, *body[start:], *tests]
        return node.with_changes(body=node.body.with_changes(body=body))

    @staticmethod
    def static(node: libcst.FunctionDef) -> bool:
        """Whether a method is a `@staticmethod`."""
        return any(
            matchers.matches(item.decorator, matchers.Name("staticmethod"))
            for item in node.decorators
        )

    def create(
        self, name: str, methods: list[libcst.FunctionDef]
    ) -> libcst.ClassDef:
        """A new class holding moved methods.

        Args:
            name: The class name.
            methods: Its methods, in module order.

        Returns:
            The class.
        """
        bases = []
        if name in self.placement.inherits:
            bases = [libcst.Arg(value=libcst.Name(self.placement.shared))]
        return libcst.ClassDef(
            name=libcst.Name(name),
            body=libcst.IndentedBlock(body=[self.docstring(name), *methods]),
            bases=bases,
            leading_lines=[libcst.EmptyLine(), libcst.EmptyLine()],
        )

    def methods(
        self, owner: str, converted: dict[int, libcst.FunctionDef]
    ) -> list[libcst.FunctionDef]:
        """The converted methods joining a class, in module order."""
        return [converted[m.index] for m in self.placement.contents(owner)]

    def build(self, module: libcst.Module) -> libcst.Module:
        """The module with its definitions moved into classes.

        Args:
            module: The module, references already rewritten; its body
                matches the surveyed one statement for statement.

        Returns:
            The restyled module.
        """
        placement = self.placement
        body = list(module.body)
        converted = {
            member.index: self.method(body[member.index], member.kind)
            for member in placement.moved.values()
        }
        fresh: dict[int, list[libcst.ClassDef]] = collections.defaultdict(list)
        for name in (placement.shared, placement.target):
            if name in placement.anchors:
                fresh[placement.anchors[name]].append(
                    self.create(name, self.methods(name, converted))
                )
        result: list[libcst.BaseStatement] = list(fresh[-1])
        for index, node in enumerate(body):
            if index in converted:
                pass
            elif isinstance(node, libcst.ClassDef):
                methods = self.methods(node.name.value, converted)
                result.append(self.extend(node, methods))
            else:
                result.append(node)
            result += fresh[index]
        return module.with_changes(body=result)
