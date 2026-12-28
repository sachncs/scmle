"""No committed text file holds an absolute path under a home directory.

A path under `/Users/<name>/`, `/home/<name>/` or `C:\\Users\\<name>` names
the machine that wrote the file and its user; a file that keeps one is
neither private nor portable. The rebuilt trail sample once stored a failed
trial's traceback with the developer's checkout path in it, and a default
argument built from the package location once printed the checkout path in
every signature.

Every text file git tracks under `tests/`, `scmle/`, `docs/`, `website/` and
`scripts/` is scanned. `benchmarks/` is scanned separately: two stored
evidence records still hold a home path and are regenerated redacted at the
evidence stage, so that test is a strict expected failure that flips when
they are fixed. Every signature in `scmle` is checked too, so a default
built from the package location cannot come back.
"""

import importlib
import inspect
from pathlib import Path
import pkgutil
import re
import subprocess

import pytest

import scmle
from scmle.causal.identification import certified
from scmle.evaluation import task_gate


class Scan:
    """Finds home paths in the text files git tracks."""

    root = Path(__file__).resolve().parents[2]
    folders = ("tests", "scmle", "docs", "website", "scripts")
    # A home directory with a user name after it, on macOS, Linux or
    # Windows, as written or JSON-escaped, with or without a path below it
    # (a stored `HOME` value ends at the name). The name class leaves out
    # `<` and `[`, so a placeholder such as `/Users/<name>/` or a pattern
    # such as this one is not a hit.
    home = re.compile(
        rb"/Users/[A-Za-z0-9._-]+"
        rb"|/home/[A-Za-z0-9._-]+"
        rb"|[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+",
        re.IGNORECASE,
    )
    # Detector cases: the redaction test feeds invented two- and
    # three-letter homes to `errors.Redactor`, and the redactor's comment
    # names two of them. Each is joined from two parts so this file is not
    # a hit itself.
    cases = {
        "tests/unit/test_failure.py": frozenset(
            b"/Users/" + name
            for name in (b"ab", b"abc", b"ab-2", b"ab.", b"ab.cfg")
        ),
        "scmle/contracts/errors.py": frozenset(
            b"/Users/" + name for name in (b"ab", b"abc.")
        ),
    }
    # Stored evidence records written before redaction; regenerated
    # redacted at the evidence stage.
    stale = (
        "benchmarks/evidence/enforcement.json",
        "benchmarks/evidence/snippets.json",
    )

    @classmethod
    def tracked(cls, *folders):
        """Lists the files git tracks under the given folders.

        Args:
            *folders: Repository-relative folders.

        Returns:
            Repository-relative paths, sorted.
        """
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", *folders],
            cwd=cls.root,
            capture_output=True,
            check=True,
        ).stdout
        return sorted(name.decode() for name in listed.split(b"\0") if name)

    @classmethod
    def hits(cls, *folders):
        """Maps each tracked text file holding a home path to its matches.

        Binary files (a NUL byte in the first 8 KiB) and the detector cases
        of `cases` are skipped.

        Args:
            *folders: Repository-relative folders.

        Returns:
            Repository-relative path to the sorted home paths found in it.
        """
        found = {}
        for name in cls.tracked(*folders):
            path = cls.root / name
            if not path.is_file():
                continue
            data = path.read_bytes()
            if b"\0" in data[:8192]:
                continue
            allowed = cls.cases.get(name, frozenset())
            matches = {
                match.group().decode(errors="replace")
                for match in cls.home.finditer(data)
                if match.group() not in allowed
            }
            if matches:
                found[name] = sorted(matches)
        return found


class TestPrivacy:
    """No tracked text file names a home directory."""

    def test_no_tracked_text_file_holds_a_home_path(self):
        assert Scan.hits(*Scan.folders) == {}

    def test_the_scan_sees_every_folder(self):
        for folder in Scan.folders:
            assert Scan.tracked(folder), folder

    def test_the_detector_finds_each_platform_and_skips_placeholders(self):
        # Each case is split at the user name so this file is not a hit.
        found = [
            bool(Scan.home.search(head + tail))
            for head, tail in (
                (b"/Users/", b"someone/x.py"),
                (b"/home/", b"someone/x.py"),
                (b'"HOME": "/Users/', b'someone"'),
                (b"C:\\Users\\", b"someone"),
                (b'"C:\\\\Users\\\\', b'someone"'),
                (b"/Users/", b"<name>/"),
                (b"/srv/", b"someone/x"),
            )
        ]
        assert found == [True, True, True, True, True, False, False]

    def test_the_detector_cases_are_still_in_their_file(self):
        for name, allowed in Scan.cases.items():
            data = (Scan.root / name).read_bytes()
            assert {m.group() for m in Scan.home.finditer(data)} == allowed

    def test_only_the_known_stale_records_in_benchmarks_hold_a_home_path(self):
        assert set(Scan.hits("benchmarks")) <= set(Scan.stale)

    @pytest.mark.xfail(
        strict=True,
        reason="enforcement.json and snippets.json hold a home path until "
        "the evidence stage regenerates them redacted",
    )
    def test_no_benchmark_file_holds_a_home_path(self):
        assert Scan.hits("benchmarks") == {}


class Signatures:
    """Finds defaults in `scmle` that name the checkout or a home path.

    Defaults are read from `__defaults__` and `__kwdefaults__`, not through
    `inspect.signature`, so no annotation is evaluated; a dataclass field
    default is a default of the generated `__init__`.
    """

    roots = (str(Scan.root), str(Path.home()))

    @classmethod
    def shows(cls, function):
        """Tells whether a function's defaults print a checkout or home path.

        Args:
            function: A plain function.

        Returns:
            The printed defaults when they hold such a path, else `None`.
        """
        defaults = [
            *(function.__defaults__ or ()),
            *(function.__kwdefaults__ or {}).values(),
        ]
        text = repr(defaults)
        return text if any(root in text for root in cls.roots) else None

    @staticmethod
    def owned(module):
        """Yields the functions and methods a module defines.

        Args:
            module: An imported module.

        Yields:
            `(dotted name, function)` pairs.
        """
        for name, value in vars(module).items():
            if getattr(value, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(value):
                yield f"{module.__name__}.{name}", value
            if inspect.isclass(value):
                for part, member in vars(value).items():
                    function = getattr(member, "__func__", member)
                    if inspect.isfunction(function):
                        yield f"{module.__name__}.{name}.{part}", function

    @classmethod
    def hits(cls):
        """Maps each function whose defaults name the checkout to them.

        Every module of `scmle` but the `__main__` entry points is imported.

        Returns:
            Dotted name to the printed defaults.
        """
        found = {}
        for info in pkgutil.walk_packages(scmle.__path__, "scmle."):
            if info.name.endswith("__main__"):
                continue
            module = importlib.import_module(info.name)
            for name, function in cls.owned(module):
                text = cls.shows(function)
                if text is not None:
                    found[name] = text
        return found


class TestSignatures:
    """No default argument puts the checkout path into a signature."""

    def test_no_default_shows_the_checkout_path(self):
        assert Signatures.hits() == {}

    def test_a_default_built_from_the_package_location_is_found(self):
        def built(path=Scan.root / "x.json", *, other=None):
            return path, other

        def resolved(path=None, *, other=Scan.root):
            return path, other

        def plain(path=None, *, other=Path("deploy")):
            return path, other

        found = [Signatures.shows(f) for f in (built, resolved, plain)]
        assert [text is not None for text in found] == [True, True, False]

    def test_the_moved_defaults_resolve_to_the_shipped_files(self, tmp_path):
        assert task_gate.Gate.load() == task_gate.Gate.load(
            task_gate.STATUS_PATH
        )
        assert (
            certified.Certificates().passed()
            == certified.Certificates(path=certified.STORE_PATH).passed()
        )
        status = tmp_path / "status.json"
        status.write_text('{"tasks": {"t": {"status": "x"}}}')
        assert task_gate.Gate.load(status).records == {"t": {"status": "x"}}
