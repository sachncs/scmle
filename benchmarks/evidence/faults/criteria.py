"""C1's registration and certificate clauses.

Registration: a gate planted in a copy of the package with no registry
entry is flagged by the registry check, and every CI step running that
check is enforced. Certificates: every certificate store the package ships
is named by product code outside its folder.
"""

import ast
import importlib
from pathlib import Path
import shutil
import tempfile
from typing import Any

import yaml

from benchmarks import registry
from benchmarks.evidence.faults import common

# The workflow whose registry step makes an unregistered gate fail CI, and
# the command that step must run (`benchmarks.registry.main`).
WORKFLOW = common.ROOT / ".github" / "workflows" / "ci.yml"


CHECK = "-m benchmarks.registry"


# Module planted into a copy of the package with a gate and no registry
# entry; the registry check must flag it.
PLANT = "planted"


PLANTED = (
    '"""A gate no registry entry names."""\n\n'
    "from scmle.contracts import errors\n\n\n"
    "def refuse() -> None:\n"
    '    """Blocks unconditionally."""\n'
    '    raise errors.BlockedError("planted")\n'
)


# The certificate stores the package ships; each must be named by product
# code outside this folder (`readers`).
STORES = common.ROOT / "scmle" / "certificates"


def sites() -> list[Any]:
    """The function of every registered gate.

    Returns:
        Each gate's raising function, resolved from its `module:qualname`.
    """
    found = []
    for gate in registry.load().values():
        module, qualname = gate.site.split(":")
        item: Any = importlib.import_module(module)
        for part in qualname.split("."):
            item = getattr(item, part)
        found.append(item)
    return found


def unscanned(directory: str, names: list[str]) -> list[str]:
    """The files `registry.scan` does not read, for `shutil.copytree`.

    Args:
        directory: The folder being copied.
        names: Its entries.

    Returns:
        Every entry that is neither a folder nor a Python module.
    """
    return [
        n
        for n in names
        if not n.endswith(".py") and not Path(directory, n).is_dir()
    ]


def steps(workflow: Path = WORKFLOW) -> list[dict[str, Any]]:
    """The CI steps that run the registry check.

    Args:
        workflow: The GitHub Actions workflow file.

    Returns:
        Per step running `CHECK`: its job, name and whether a failure of
        the check fails the job (no `continue-on-error`, no `|| true`).
    """
    loaded = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
    found = []
    for job, body in (loaded.get("jobs") or {}).items():
        for step in body.get("steps") or []:
            command = str(step.get("run", ""))
            if CHECK not in command:
                continue
            loose = bool(step.get("continue-on-error")) or "|| true" in command
            found.append(
                {
                    "job": job,
                    "name": step.get("name", command),
                    "enforced": not loose,
                }
            )
    return found


def registration(package: Path = registry.PACKAGE) -> dict[str, Any]:
    """Plants a gate that registers nothing and runs the registry check.

    The package's modules are copied, `PLANTED` is added as `PLANT`, and
    the copy is scanned against `gates.toml` as `benchmarks.registry.main`
    scans the package; CI runs that check (`steps`).

    Args:
        package: The package to copy.

    Returns:
        The planted site, the problems the plant added (`flagged`), the
        problems of the unplanted copy (`baseline`) and the CI steps.
    """
    gates = registry.load()
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / package.name
        shutil.copytree(package, copy, ignore=unscanned)
        baseline = registry.compare(gates, registry.scan(copy))
        (copy / f"{PLANT}.py").write_text(PLANTED, encoding="utf-8")
        planted = registry.compare(gates, registry.scan(copy))
    return {
        "site": f"{package.name}.{PLANT}:refuse",
        "flagged": [p for p in planted if p not in baseline],
        "baseline": baseline,
        "steps": steps(),
    }


def literals(tree: ast.AST) -> set[str]:
    """The string constants of a module, docstrings excluded.

    Args:
        tree: The parsed module.

    Returns:
        Every string constant that is not a module, class or function
        docstring.
    """
    documented = set()
    kinds = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    for node in ast.walk(tree):
        if isinstance(node, kinds) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(
                first.value, ast.Constant
            ):
                documented.add(id(first.value))
    return {
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in documented
    }


def readers(
    stores: Path = STORES, package: Path = registry.PACKAGE
) -> dict[str, list[str]]:
    """Each certificate store and the product modules that name it.

    Args:
        stores: The folder of certificate stores.
        package: The product package.

    Returns:
        Store file name to the modules (outside `stores`) with a string
        literal naming it; an empty list is a store no product code reads.
    """
    sources = {}
    for path in sorted(package.rglob("*.py")):
        if path.parent == stores:
            continue
        parts = path.relative_to(package.parent).with_suffix("").parts
        tree = ast.parse(path.read_text(encoding="utf-8"))
        sources[".".join(parts)] = literals(tree)
    return {
        store.name: sorted(
            m
            for m, found in sources.items()
            if any(store.name in t for t in found)
        )
        for store in sorted(stores.glob("*.json"))
    }
