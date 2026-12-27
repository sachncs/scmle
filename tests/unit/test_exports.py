"""The website's supported-exports list matches the pinned public surface."""

import importlib
import inspect
import logging
from pathlib import Path
import re

import scmle
from scripts import check_api_compatibility

PAGE = (
    Path(__file__).resolve().parents[2]
    / "website"
    / "src"
    / "pages"
    / "docs"
    / "api.astro"
)
HEADING = "<h2>What is safe to depend on</h2>"
STATEMENT = re.compile(r"<code>from ([\w.]+) import ([\w, ]+)</code>")


def section() -> str:
    """Return the page text from the exports heading to the next heading."""
    text = PAGE.read_text(encoding="utf-8")
    start = text.index(HEADING) + len(HEADING)
    end = text.index("<h2>", start)
    return text[start:end]


def listed() -> list[tuple[str, str]]:
    """Return every (module, name) pair the exports list names, in order."""
    pairs = []
    for module, names in STATEMENT.findall(section()):
        for name in names.split(","):
            pairs.append((module, name.strip()))
    return pairs


def test_exports_list_names_each_import_once() -> None:
    pairs = listed()
    assert pairs, "the exports list names no import statements"
    assert len(pairs) == len(set(pairs)), "the exports list repeats a name"


def test_exports_list_imports_as_written() -> None:
    missing = []
    for module, name in listed():
        if not hasattr(importlib.import_module(module), name):
            missing.append(f"{module}.{name}")
    assert not missing, missing


def test_exports_list_is_the_pinned_surface() -> None:
    pinned = {
        (module, name)
        for module, names in check_api_compatibility.ROOT_SURFACES.items()
        for name in names
    }
    assert set(listed()) == pinned


def test_exports_list_states_the_root_exports_nothing() -> None:
    # Every module keeps a `logger` (plan section 3a, B5); it is not an
    # export.
    public = [
        name
        for name, value in vars(scmle).items()
        if not name.startswith("__")
        and not inspect.ismodule(value)
        and not isinstance(value, logging.Logger)
    ]
    assert public == []
    assert "<code>__version__</code>" in section()
