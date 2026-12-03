"""The snippets of the scanned pages: what a block is and where it is.

A Markdown page's fenced blocks (`fences`) and a site page's `<pre><code>`
blocks (`blocks`), each a `Snippet` with its declared language, its marks
and the paragraph above it; `cap` sets the time cap from them. The rules
are those of `benchmarks.evidence.snippets`.
"""

import dataclasses
import html
from pathlib import Path
import re

from benchmarks.evidence import guarantees
from scmle.contracts import errors

KINDS = {
    "bash": "shell",
    "sh": "shell",
    "shell": "shell",
    "console": "shell",
    "python": "python",
    "json": "json",
    "toml": "toml",
    "powershell": "powershell",
    "text": "output",
    "output": "output",
}
SAVED = {"python": ".py", "json": ".json", "toml": ".toml"}
# The cap scales with the longest search a page asks for: a run spends its
# `--budget` on the search, and profiling, the one test and packaging took
# well under the search on the tables the docs use (the site quickstart's
# 60 s run finished in about 30 s), so twice the budget leaves the rest of
# the run as much time again. FLOOR covers a page with no budget: the
# slowest command without one, `pip install .` of the package with its
# locked dependencies, took under 150 s on a cold cache.
MARGIN = 2.0
FLOOR = 300.0
FENCE = re.compile(r"^(\s*)(```+|~~~+)\s*([^\n`]*)$")
BLOCK = re.compile(
    r"<pre\b[^>]*>\s*<code\b([^>]*)>(.*?)</code>\s*</pre>",
    re.DOTALL | re.IGNORECASE,
)
LANGUAGE = re.compile(r"\blanguage-([\w-]+)")
MARKS = re.compile(r"data-snippet\s*=\s*\"([^\"]*)\"")
SOURCE = re.compile(r"set:html\s*=\s*\{\s*(\w+)\s*\}")
LITERAL = re.compile(r"\A\s*\{\s*`(.*)`\s*\}\s*\Z", re.DOTALL)
TAG = re.compile(r"<[^>]+>")
PROMPT = re.compile(r"^\$ ", re.MULTILINE)
BUDGET = re.compile(r"--budget\s+(\d+(?:\.\d+)?)")
NAMED = re.compile(r"(?:`|<code>)([\w./-]+\.(?:py|json|toml))(?:`|</code>)")
CHECKED = re.compile(r"\$\?")
PLACEHOLDER = re.compile(r"<[^<>\n]+>|\[[^\]\n]+\]|\.\.\.")


@dataclasses.dataclass(frozen=True)
class Snippet:
    """One code block of a page.

    Attributes:
        doc: The page's path relative to the repository root.
        line: 1-based line of the block's opening fence or `<pre>`.
        language: The declared language, empty when none is declared.
        text: The block's code.
        lead: The text of the paragraph just above the block.
        background: Whether the page leaves this service running.
        refused: Whether the page shows this command being refused.
        synopsis: Whether the block is a usage pattern, not a command.
    """

    doc: str
    line: int
    language: str
    text: str
    lead: str = ""
    background: bool = False
    refused: bool = False
    synopsis: bool = False

    @property
    def kind(self) -> str:
        """`shell`, `python`, `json`, `toml`, `powershell`, `output` or ``."""
        return KINDS.get(self.language, "")

    @property
    def name(self) -> str:
        """The file name the lead-in says to save the block as, or ``."""
        suffix = SAVED.get(self.kind)
        if suffix is None or "save" not in self.lead.lower():
            return ""
        found = [n for n in NAMED.findall(self.lead) if n.endswith(suffix)]
        return Path(found[-1]).name if found else ""


def fences(text: str, name: str) -> list[Snippet]:
    """The fenced code blocks of a Markdown page.

    Args:
        text: The Markdown source.
        name: The page's path relative to the repository root.

    Returns:
        One snippet per fenced block, in order.

    Raises:
        InputError: If a fence is never closed.
    """
    found = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        opening = FENCE.match(lines[index])
        if opening is None:
            index += 1
            continue
        indent, marker, info = opening.groups()
        words = info.split()
        body = []
        close = index + 1
        while close < len(lines) and not lines[close].strip().startswith(
            marker
        ):
            body.append(lines[close].removeprefix(indent))
            close += 1
        if close == len(lines):
            message = f"{name}:{index + 1}: unclosed code fence"
            raise errors.InputError(message)
        found.append(
            Snippet(
                doc=name,
                line=index + 1,
                language=words[0].lower() if words else "",
                text="\n".join(body) + "\n",
                lead=lead(lines, index),
                background="background" in words[1:],
                refused="refused" in words[1:],
                synopsis="synopsis" in words[1:],
            )
        )
        index = close + 1
    return found


def lead(lines: list[str], index: int) -> str:
    """The paragraph just above a line, joined into one string.

    Args:
        lines: The page's lines.
        index: 0-based index of the block's first line.

    Returns:
        The non-blank lines above `index` up to the previous blank line.
    """
    above: list[str] = []
    cursor = index - 1
    while cursor >= 0 and not lines[cursor].strip():
        cursor -= 1
    while cursor >= 0 and lines[cursor].strip():
        above.insert(0, lines[cursor].strip())
        cursor -= 1
    return " ".join(above)


def blocks(text: str, name: str) -> list[Snippet]:
    """The `<pre><code>` blocks of a site page.

    Args:
        text: The page's source.
        name: The page's path relative to the repository root.

    Returns:
        One snippet per block, in order.

    Raises:
        InputError: If a `set:html` names no template literal of the page.
    """
    found = []
    for match in BLOCK.finditer(text):
        attributes, body = match.groups()
        source = SOURCE.search(attributes)
        if source is not None:
            literal = re.search(
                r"\b" + source.group(1) + r"\s*=\s*`(.*?)`;", text, re.DOTALL
            )
            if literal is None:
                message = (
                    f"{name}: set:html names {source.group(1)}, "
                    "which is not a template literal of the page"
                )
                raise errors.InputError(message)
            body = literal.group(1)
        else:
            inner = LITERAL.match(body)
            if inner is not None:
                body = inner.group(1)
        body = body.replace("\\\\", "\\").replace("\\`", "`")
        code = PROMPT.sub("", html.unescape(TAG.sub("", body)))
        language = LANGUAGE.search(attributes)
        marks = MARKS.search(attributes)
        words = marks.group(1).split() if marks else []
        above = [
            line for line in text[: match.start()].splitlines() if line.strip()
        ] or [""]
        found.append(
            Snippet(
                doc=name,
                line=text.count("\n", 0, match.start()) + 1,
                language=language.group(1).lower() if language else "",
                text=code.rstrip("\n") + "\n",
                lead=" ".join(html.unescape(above[-1]).split()),
                background="background" in words,
                refused="refused" in words,
                synopsis="synopsis" in words,
            )
        )
    return found


def extract(text: str, name: str) -> list[Snippet]:
    """The snippets of one page, Markdown or site source.

    Args:
        text: The page's source.
        name: Its path relative to the repository root; a name not ending
            in `.md` is read as a site page.

    Returns:
        The page's snippets, in order.
    """
    return fences(text, name) if name.endswith(".md") else blocks(text, name)


def gather(root: Path) -> list[Snippet]:
    """Every snippet of every scanned page.

    Args:
        root: Repository root.

    Returns:
        The snippets, page by page in the order of `guarantees.collect`.
    """
    found: list[Snippet] = []
    for path in guarantees.collect(root):
        name = path.relative_to(root).as_posix()
        found += extract(path.read_text(encoding="utf-8"), name)
    return found


def cap(snippets: list[Snippet]) -> float:
    """The time cap: `MARGIN` times the largest documented `--budget`.

    Args:
        snippets: The population.

    Returns:
        Seconds, never below `FLOOR`.
    """
    budgets = [
        float(b)
        for s in snippets
        if s.kind == "shell"
        for b in BUDGET.findall(s.text)
    ]
    return max(FLOOR, MARGIN * max(budgets, default=0.0))


def deliberate(text: str, line: int) -> bool:
    """Whether the command at a line is followed by one that reads `$?`.

    Args:
        text: The shell snippet.
        line: 1-based line, within the snippet, where the failing command
            starts.

    Returns:
        True when the next command of the snippet reads the exit status.
    """
    lines = text.splitlines()
    cursor = line - 1
    while cursor < len(lines) and lines[cursor].rstrip().endswith("\\"):
        cursor += 1
    for following in lines[cursor + 1 :]:
        if following.strip() and not following.strip().startswith("#"):
            return CHECKED.search(following) is not None
    return False
