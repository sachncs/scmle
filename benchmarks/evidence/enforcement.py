"""C12 evidence: an audit of whether linked tests enforce their guarantee.

The C12 registration (`docs/preregistration/c12.md`, "Statistic") asks of a
random sample of links between a documented guarantee and its test: would
the test fail if the guarantee were false? `benchmarks.evidence.guarantees`
only finds the links; this module audits a sample of them.

The sample (`draw`): every link of a measurement, a (doc, line, test)
triple, sorted and drawn without replacement by `random.Random(SEED)`;
`size()` links, the fewest with which zero non-enforcing links bound the
non-enforcing share at `BOUND` (`acceptance.Ceiling(BOUND)` at the
registered `alpha`; 59 at `alpha` = 0.05, since 0.95 ** 59 < 0.05). The
registration fixes the seed in the commit that adds the audit, so the sample
is drawn once and frozen: `PROBES_PATH` holds one probe per drawn link,
with the line it had when drawn. A later edit to the docs or tests does not
redraw it; a sampled link that is gone from the current measurement is
`lost`, never replaced. A probe whose test was found not to enforce its
statement may be repointed to another test linked to the same statement;
it keeps its doc, quote and edits and records the test it replaced, so the
first result stays the one to report against the draw.

The audit of one link (a probe in `PROBES_PATH`): one or more edits that
make the documented statement false in the product (a deleted refusal, a
reversed comparison, a changed default, an edited shipped file), each an
exact text that must occur once in its file. In a copy of the working tree
(`bench`; the tree itself is never edited) the linked test first runs
unedited, then with the edits, each in a fresh `pytest` process. The link
is

* `enforcing` when the test passes unedited and fails edited;
* `not_enforcing` when it passes both ways: the statement is false and
  the test does not notice;
* `baseline_failed` when it fails unedited, so the audit says nothing;
* `stale` when an edit's text no longer occurs exactly once;
* `lost` when the sampled link is no longer in the measurement.

Fewer probes than `size()` count as `unprobed`.

Every outcome other than `enforcing` counts against the audit, so a link
cannot leave the sample by being hard to probe. Verdict: `pass` only when
all `size()` links are enforcing. The registration has no acceptance
variable for the audit, so the scorecard does not read it; its result is
reported.

    python -m benchmarks.evidence.enforcement --list     # a fresh draw
    python -m benchmarks.evidence.enforcement --report   # run, print
    python -m benchmarks.evidence.enforcement --write
"""

import argparse
from collections.abc import Callable
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

from benchmarks import acceptance
from benchmarks.evidence import guarantees
from scmle.assurance.detectors import hashing
from scmle.contracts import errors

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = Path(__file__).with_name("enforcement.json")
PROBES_PATH = Path(__file__).with_name("enforcement.toml")
# Fixed in the commit that adds the audit, as the registration requires
# ("drawn with a seed fixed in the commit that adds it"): the claim number.
SEED = 12
# Largest non-enforcing share the audit may leave unexcluded: the
# registration's ceiling, `Ceiling(0.05)` at `alpha`.
BOUND = 0.05
# Seconds one linked test may run before it counts as failed: the slowest
# linked test measured (an integration run, about 60 s) times the five-fold
# margin a loaded machine needs; a hung test is a failure, never a pass.
TIMEOUT = 300.0
# Shown output kept per run: enough for the pytest summary line.
TAIL = 400
# Counts that are not outcomes, left out of the value text.
FIXED = frozenset({"enforcing", "sampled", "links"})


@dataclasses.dataclass(frozen=True)
class Edit:
    """One exact replacement in one file of the copy.

    Attributes:
        path: Repository-relative file.
        old: Text that must occur exactly once.
        new: Its replacement.
    """

    path: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class Probe:
    """How one sampled link is audited.

    Attributes:
        doc: The scanned doc holding the guarantee.
        line: Its line when the sample was drawn.
        quote: Text the guarantee contains, which finds it again when its
            line moves.
        test: The linked test, `tests/path.py::name`.
        falsifies: Why the edits make the documented statement false.
        edits: The edits, applied together.
    """

    doc: str
    line: int
    quote: str
    test: str
    falsifies: str
    edits: tuple[Edit, ...]


def size() -> int:
    """The number of links sampled.

    Returns:
        The fewest links with which zero non-enforcing ones bound the
        share at `BOUND` at the registered `alpha`.
    """
    alpha = acceptance.load()["alpha"].value
    return acceptance.Ceiling(BOUND).minimum(alpha)


def draw(document: dict[str, Any]) -> list[tuple[str, int, str]]:
    """The sampled links of a guarantees measurement.

    Args:
        document: A `guarantees.measure` result.

    Returns:
        `size()` links, (doc, line, test), sorted.
    """
    found = links(document)
    return sorted(random.Random(SEED).sample(found, min(size(), len(found))))


def links(document: dict[str, Any]) -> list[tuple[str, int, str]]:
    """Every link of a guarantees measurement.

    Args:
        document: A `guarantees.measure` result.

    Returns:
        Each (doc, line, test), sorted.
    """
    return sorted(
        {
            (g["doc"], g["line"], test)
            for g in document["guarantees"]
            for test in g["tests"]
        }
    )


def load(path: Path = PROBES_PATH) -> list[Probe]:
    """Reads the probes.

    Args:
        path: The probes file.

    Returns:
        Every probe, in file order.

    Raises:
        InputError: If a probe lacks a field or an edit.
    """
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    found = []
    for entry in document.get("probe", []):
        try:
            edits = tuple(
                Edit(e["path"], e["old"], e["new"]) for e in entry["edit"]
            )
            found.append(
                Probe(
                    entry["doc"],
                    entry["line"],
                    entry["quote"],
                    entry["test"],
                    entry["falsifies"],
                    edits,
                )
            )
        except KeyError as missing:
            message = f"enforcement: a probe lacks {missing}"
            raise errors.InputError(message) from missing
        if not edits:
            message = f"enforcement: the probe of {entry['test']} has no edit"
            raise errors.InputError(message)
    return found


def locate(probe: Probe, document: dict[str, Any]) -> int | None:
    """The current line of a probe's link.

    Args:
        probe: The probe.
        document: A `guarantees.measure` result.

    Returns:
        The line of the guarantee in the probe's doc that holds its quote and
        links its test, nearest the line it had when drawn; None when the
        link is gone.
    """
    lines = [
        int(g["line"])
        for g in document["guarantees"]
        if g["doc"] == probe.doc
        and probe.test in g["tests"]
        and probe.quote in g["text"]
    ]
    if not lines:
        return None
    return min(lines, key=lambda line: abs(line - probe.line))


def bench(root: Path, target: Path) -> Path:
    """A copy of the working tree: tracked and untracked, not ignored.

    Args:
        root: Repository root.
        target: An empty directory.

    Returns:
        The copy's root.

    Raises:
        InputError: If git cannot list the tree.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if listed.returncode != 0:
        message = f"enforcement: git ls-files failed: {listed.stderr!r}"
        raise errors.InputError(message)
    for name in listed.stdout.decode("utf-8").split("\0"):
        source = root / name
        if name and source.is_file():
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return target


def run(test: str, tree: Path) -> tuple[bool, str]:
    """Runs one test in a fresh process against the copy.

    Args:
        test: `tests/path.py::name`.
        tree: The copy's root, first on the import path.

    Returns:
        Whether it passed, and the end of its output.
    """
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    environment = {
        k: v for k, v in os.environ.items() if not k.startswith("SCMLE_")
    }
    environment["PYTHONPATH"] = str(tree)
    # No bytecode: an edit of the same length within the same second as the
    # unedited run would otherwise be served from the stale cache.
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(
            [*command, test],
            cwd=tree,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TIMEOUT} s"
    return done.returncode == 0, done.stdout[-TAIL:]


def apply(edits: tuple[Edit, ...], tree: Path) -> dict[str, str] | None:
    """Applies the edits to the copy.

    Args:
        edits: The edits.
        tree: The copy's root.

    Returns:
        Each edited file's original text, to restore; None, with nothing
        changed, when an edit's text does not occur exactly once.
    """
    texts: dict[str, str] = {}
    for edit in edits:
        path = tree / edit.path
        if edit.path not in texts:
            if not path.is_file():
                return None
            texts[edit.path] = path.read_text(encoding="utf-8")
    changed = dict(texts)
    for edit in edits:
        if changed[edit.path].count(edit.old) != 1:
            return None
        changed[edit.path] = changed[edit.path].replace(edit.old, edit.new)
    for name, text in changed.items():
        (tree / name).write_text(text, encoding="utf-8")
    return texts


def restore(texts: dict[str, str], tree: Path) -> None:
    """Puts the edited files of the copy back.

    Args:
        texts: Each edited file's original text.
        tree: The copy's root.
    """
    for name, text in texts.items():
        (tree / name).write_text(text, encoding="utf-8")


def examine(
    link: tuple[str, int, str],
    probe: Probe | None,
    tree: Path,
    baselines: dict[str, tuple[bool, str]],
) -> dict[str, Any]:
    """Audits one sampled link.

    Args:
        link: (doc, line, test).
        probe: Its probe, or None when the link is gone.
        tree: The copy's root.
        baselines: Each test's unedited run, filled as tests are run.

    Returns:
        The link's record: its outcome, why the edits falsify the
        statement and the end of each run's output.
    """
    doc, line, test = link
    record: dict[str, Any] = {"doc": doc, "line": line, "test": test}
    if probe is None:
        return {**record, "outcome": "lost"}
    record["falsifies"] = probe.falsifies
    record["edits"] = sorted({e.path for e in probe.edits})
    if test not in baselines:
        baselines[test] = run(test, tree)
    passed, shown = baselines[test]
    if not passed:
        return {**record, "outcome": "baseline_failed", "baseline": shown}
    texts = apply(probe.edits, tree)
    if texts is None:
        return {**record, "outcome": "stale"}
    try:
        survived, output = run(test, tree)
    finally:
        restore(texts, tree)
    outcome = "not_enforcing" if survived else "enforcing"
    return {**record, "outcome": outcome, "edited": output}


def fingerprint(root: Path, probes: list[Probe]) -> str:
    """Hash of the probes file, every edited file and every probed test.

    Args:
        root: Repository root.
        probes: The probes.

    Returns:
        A SHA-256 hex digest; it changes when an audited input changes.
    """
    names = {PROBES_PATH.relative_to(ROOT).as_posix()}
    for probe in probes:
        names.add(probe.test.split("::")[0])
        names.update(e.path for e in probe.edits)
    digest = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        digest.update(name.encode("utf-8"))
        if path.is_file():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def measure(
    root: Path = ROOT,
    echo: Callable[[dict[str, Any]], None] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Draws the sample and audits every link of it.

    Args:
        root: Repository root.
        echo: Called with each link's record as soon as it is audited.
        limit: Audit only the first links of the sample (a report, never
            written).

    Returns:
        The document written to `RESULTS_PATH`.
    """
    started = time.monotonic()
    code = hashing.Code(
        objects=(draw, locate, apply, examine, run, bench)
    ).digest()
    document = guarantees.measure(root)
    probes = load()
    paired: list[tuple[tuple[str, int, str], Probe | None]] = []
    for written in probes[:limit]:
        line = locate(written, document)
        link = (
            written.doc,
            written.line if line is None else line,
            written.test,
        )
        paired.append((link, None if line is None else written))
    records = []
    baselines: dict[str, tuple[bool, str]] = {}
    with tempfile.TemporaryDirectory(prefix="enforcement-") as base:
        tree = bench(root, Path(base))
        for link, probe in paired:
            record = examine(link, probe, tree, baselines)
            records.append(record)
            if echo is not None:
                echo(record)
    counts = {"sampled": len(probes), "links": len(records)}
    if limit is None and len(probes) < size():
        counts["unprobed"] = size() - len(probes)
    for record in records:
        counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
    return {
        "version": 1,
        "claim": "C12",
        "clause": "a linked test would fail if its guarantee were false",
        "definition": {
            "seed": SEED,
            "bound": BOUND,
            "sample": size(),
            "population": len(links(document)),
        },
        "counts": counts,
        "links": records,
        "content_hash": fingerprint(root, probes),
        "code_hash": code,
        "seconds": round(time.monotonic() - started, 1),
    }


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The audit's value text and verdict.

    Args:
        document: A results document; read from `RESULTS_PATH` when None.

    Returns:
        The value text and `pass`, `fail` or `not measured` (missing or
        stale). Reported only: no acceptance variable decides it.
    """
    if document is None:
        if not RESULTS_PATH.exists():
            return "enforcement.json is missing", "not measured"
        document = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if document.get("content_hash") != fingerprint(ROOT, load()):
            return "enforcement: result is for other probes", "not measured"
    counts = document["counts"]
    enforcing = counts.get("enforcing", 0)
    others = ", ".join(
        f"{counts[k]} {k}" for k in sorted(counts) if k not in FIXED
    )
    value = (
        f"{enforcing}/{document['definition']['sample']} audited links "
        f"enforce their guarantee ({others or 'none other'})"
    )
    clean = enforcing == document["definition"]["sample"]
    return value, "pass" if clean else "fail"


def show(record: dict[str, Any]) -> None:
    """Prints one audited link.

    Args:
        record: Its record.
    """
    where = f"{record['doc']}:{record['line']}"
    print(f"{record['outcome']}\t{where}\t{record['test']}", flush=True)


def main(arguments: list[str] | None = None) -> int:
    """Lists the sample, or runs, reports or writes the audit.

    Args:
        arguments: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        0 for `--list` and `--write`; for `--report`, 0 when every audited
        link enforces its guarantee and 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--report", nargs="?", const=0, type=int, metavar="N")
    mode.add_argument("--write", action="store_true")
    options = parser.parse_args(arguments)
    if options.list:
        document = guarantees.measure(ROOT)
        frozen = {(p.doc, locate(p, document), p.test) for p in load()}
        for link in draw(document):
            state = "frozen" if link in frozen else "new"
            print(f"{state}\t{link[0]}:{link[1]}\t{link[2]}")
        return 0
    if options.report is not None:
        document = measure(echo=show, limit=options.report or None)
        print(json.dumps(document["counts"]))
        return 0 if summary(document)[1] == "pass" else 1
    document = measure()
    RESULTS_PATH.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    value, verdict = summary(document)
    print(json.dumps({"value": value, "verdict": verdict}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
