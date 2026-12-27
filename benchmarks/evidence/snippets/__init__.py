"""C12 evidence: every snippet and command in the docs runs in a fresh process.

The second clause of C12 (`docs/preregistration/c12.md`). The population is
that of `benchmarks.evidence.guarantees`: `README.md`, every Markdown file
under `docs/` and the site source under `website/src`.

What a snippet is: every fenced code block of a Markdown file, and every
`<pre><code>` block of a site page (its text, a `{`...`}` template literal,
or the front-matter template literal a `set:html={name}` names). Each one
declares its language: the fence's info string, or a `language-<name>`
class on the `<code>` element. The language decides what running means:

* `bash`, `sh`, `shell`, `console`: the block is a shell script, run by
  `bash` with `pipefail`. It fails when any command fails, unless the next
  command of the block reads `$?` (the page shows that exit code on
  purpose). A leading `$ ` prompt is dropped.
* `python`: the block is a script, run by the `python` found on the page's
  `PATH`.
* `json` and `toml`: the block is a document; it runs when it parses.
* `powershell`: run by `pwsh` where it is installed, and `skipped`
  otherwise.
* `text` (and `output`): shown output, not code. It is counted under
  `outputs` and not run.

A block that declares no language, or one not listed, fails: nothing may
leave the population by being unlabelled.

How a page runs: as a reader would follow it, top to bottom, in a fresh
empty folder that is also `HOME`, with no `SCMLE_*` variable set. What the
page finds does not depend on the machine or on how the measurement was
started (`Bench`): first on `PATH` is a fresh environment of its own holding
a snapshot of the working tree (`snapshot`) installed, not editable, with its
locked dependencies and no extra (`install`), so a page that needs an extra
must install it as a reader would; then the tools of `TOOLS`; then only
`os.defpath`. That environment's Python is the measuring interpreter
(`sys.executable`: its version, build and architecture), and uv inside a
page finds that interpreter and no other the machine holds (`pythons`).
The pages install the package from its GitHub URL (`ORIGIN`);
that URL reaches the same snapshot (through the `HOME` folder's git
configuration), so a run measures the code the stored result names, not the
last published commit nor whatever another checkout or environment holds.
Each snippet is a fresh process; what a reader's terminal keeps between
commands (the working directory and the exported variables) carries from one
shell snippet to the next. A Python, JSON or TOML block whose lead-in
paragraph says to save it under a name of its kind (`save ...
read_results.py`) is written there; a Python file is then counted as run
when a later shell snippet of the page runs it, and is run directly
otherwise. Three marks, a word after the language in a fence's info string
or in a `data-snippet="..."` attribute on `<code>`, state what the page
shows. `background`: the block starts a service the page leaves running; it
runs when it is still alive `SETTLE` seconds after starting, and it is
stopped when the page ends. `refused`: the page shows the command being
refused; it runs when it exits non-zero, and fails when it succeeds.
`synopsis`: the block is a usage pattern with placeholders (`<sha>`,
`[--budget SECONDS]`, `...`), not a command; it is not run, and it is
counted and listed under `synopses` so the report shows every one. A
synopsis with no placeholder fails: it is a command, and a command runs.

A block that fails for what this machine lacks, not for the page, is
`skipped` with `not run: <reason>` (`availability`): a container engine or
other tool of `availability.ENGINES` not on the page's `PATH` or not
running, a dependency the package declares with no wheel for the measuring
interpreter and platform, or a later block's import of what that failed
install would have brought. A skip is never counted as run.

The time cap: `MARGIN` times the largest `--budget` a shell snippet sets
(never below `FLOOR`); a snippet still running at the cap fails.

Verdict: `pass` only when at least one snippet was found and every one ran;
`fail` when one failed or was skipped. A run depends on the product, so the
stored result goes stale when a scanned doc, the package source, the lock
file or this module changes.

`extraction` finds the snippets, `terminal` runs them and `availability`
tells what the machine lacks from a page's failure; this module
hashes what a run depends on, runs every page and keeps the result.

    python -m benchmarks.evidence.snippets --list           # extract only
    python -m benchmarks.evidence.snippets --report [DOC]   # run, print
    python -m benchmarks.evidence.snippets --write
    python -m benchmarks.evidence.snippets --check
"""

import argparse
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from benchmarks.evidence import guarantees
from benchmarks.evidence.snippets import availability
from benchmarks.evidence.snippets import extraction
from benchmarks.evidence.snippets import terminal
from scmle.assurance.detectors import hashing

ROOT = Path(__file__).resolve().parents[3]
RESULTS_PATH = Path(__file__).parent.with_name("snippets.json")


def tally(records: list[dict[str, Any]]) -> dict[str, int]:
    """Counts snippets by outcome.

    Args:
        records: Records from `follow`.

    Returns:
        `snippets` (code blocks, outputs and synopses excluded), `ran`,
        `failed`, `skipped`, `outputs` and `synopses`.
    """
    count = {
        status: sum(1 for r in records if r["status"] == status)
        for status in ("ran", "failed", "skipped", "output", "synopsis")
    }
    return {
        "snippets": count["ran"] + count["failed"] + count["skipped"],
        "ran": count["ran"],
        "failed": count["failed"],
        "skipped": count["skipped"],
        "outputs": count["output"],
        "synopses": count["synopsis"],
    }


def fingerprint(root: Path) -> str:
    """Hash of everything a run depends on.

    Args:
        root: Repository root.

    Returns:
        64 lowercase hexadecimal characters over this package's code
        (every module of `benchmarks.evidence.snippets`), the scanned
        pages, the package source and the lock file.
    """
    digest = hashlib.sha256()
    for module in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(module.read_bytes())
    digest.update(Path(guarantees.__file__).read_bytes())
    paths = guarantees.collect(root)
    paths += sorted((root / "scmle").rglob("*.py"))
    paths += [root / n for n in ("pyproject.toml", "uv.lock")]
    for path in paths:
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def measure(
    root: Path = ROOT,
    only: str | None = None,
    echo: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """Runs every snippet of every page, page by page.

    The code and content hashes are taken before anything runs, so the
    result names the code and docs it was measured with even when a file
    changes during the run.

    Args:
        root: Repository root.
        only: A page path to run alone (for a report; never written).
        echo: Called with each page's records as soon as the page ends.

    Returns:
        The document written to `RESULTS_PATH`.
    """
    started = time.monotonic()
    code = hashing.Code(
        objects=(
            extraction.fences,
            extraction.blocks,
            extraction.deliberate,
            extraction.cap,
            terminal.follow,
            terminal.snapshot,
            terminal.furnish,
            terminal.install,
            terminal.pythons,
            availability.diagnose,
            availability.cascade,
            availability.judge,
            tally,
        )
    ).digest()
    content = fingerprint(root)
    snippets = extraction.gather(root)
    limit = extraction.cap(snippets)
    pages: dict[str, list[extraction.Snippet]] = {}
    for snippet in snippets:
        if only is None or snippet.doc == only:
            pages.setdefault(snippet.doc, []).append(snippet)
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="snippets-") as base:
        source = terminal.snapshot(root, Path(base))
        bench = terminal.furnish(source, Path(base))
        for page in pages.values():
            done = terminal.follow(page, Path(base), limit, bench=bench)
            records += done
            if echo is not None:
                echo(done)
    return {
        "version": 1,
        "claim": "C12",
        "clause": "every snippet and command runs in a fresh process",
        "definition": {
            "docs": "the pages benchmarks.evidence.guarantees scans",
            "kinds": extraction.KINDS,
            "cap_seconds": limit,
            "platform": sys.platform,
            "interpreter": availability.interpreter(),
            "environment": (
                "per page: uv venv --seed --python <interpreter>, "
                "uv sync --frozen --no-dev "
                "--no-editable of the working-tree snapshot; then "
                + ", ".join(terminal.TOOLS)
                + "; then "
                "os.defpath"
            ),
        },
        "counts": tally(records),
        "snippets": records,
        "content_hash": content,
        "seconds": round(time.monotonic() - started, 1),
        "code_hash": code,
    }


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The scorecard value text and verdict.

    Args:
        document: A results document; read from `RESULTS_PATH` when None.

    Returns:
        The value text and `pass`, `fail` or `not measured` (missing,
        stale or empty).
    """
    if document is None:
        if not RESULTS_PATH.exists():
            return "snippets.json is missing", "not measured"
        document = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if document.get("content_hash") != fingerprint(ROOT):
            return "snippets: result is for other docs or code", "not measured"
    counts = document["counts"]
    if counts["snippets"] == 0:
        return "no snippet found", "not measured"
    value = (
        f"{counts['ran']}/{counts['snippets']} snippets run in a fresh "
        f"process ({counts['failed']} failed, {counts['skipped']} skipped; "
        f"{counts.get('synopses', 0)} usage synopses not run)"
    )
    clean = counts["failed"] == 0 and counts["skipped"] == 0
    return value, "pass" if clean else "fail"


def show(records: list[dict[str, Any]]) -> None:
    """Prints each failed, skipped or synopsis snippet of a page.

    Args:
        records: One page's records.
    """
    for record in records:
        if record["status"] in ("failed", "skipped", "synopsis"):
            reason = record["reason"].strip().splitlines() or [""]
            where = f"{record['doc']}:{record['line']}"
            print(f"{where}\t{record['status']}\t{reason[0]}", flush=True)


def main(arguments: list[str] | None = None) -> int:
    """Lists, reports, writes or checks the snippet result.

    Args:
        arguments: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        0 on success; for `--check` and `--report`, 1 when a snippet
        failed or the stored result is stale.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--report", nargs="?", const="", metavar="DOC")
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    if options.list:
        for snippet in extraction.gather(ROOT):
            print(f"{snippet.doc}:{snippet.line}\t{snippet.language or '-'}")
        return 0
    if options.report is not None:
        document = measure(only=options.report or None, echo=show)
        print(json.dumps(document["counts"]))
        return 0 if summary(document)[1] == "pass" else 1
    if options.write:
        document = measure()
        RESULTS_PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        value, verdict = summary(document)
        print(json.dumps({"value": value, "verdict": verdict}))
        return 0
    value, verdict = summary()
    print(json.dumps({"value": value, "verdict": verdict}))
    return 0 if verdict == "pass" else 1
