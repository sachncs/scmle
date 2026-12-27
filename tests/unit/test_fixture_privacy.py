"""No committed fixture holds an absolute path under a home directory.

A path under `/Users/`, `/home/` or `C:\\Users` names the machine that
wrote the fixture and its user; a fixture that keeps one is neither private
nor portable. The rebuilt trail sample once stored a failed trial's
traceback with the developer's checkout path in it.
"""

from pathlib import Path
import re

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

# A home directory on macOS, Linux or Windows, as written or JSON-escaped.
HOME = re.compile(rb"/Users/|/home/|[A-Za-z]:\\+Users", re.IGNORECASE)


def test_no_fixture_holds_a_home_path():
    found = [
        str(path.relative_to(FIXTURES))
        for path in sorted(FIXTURES.rglob("*"))
        if path.is_file() and HOME.search(path.read_bytes())
    ]
    assert found == []
