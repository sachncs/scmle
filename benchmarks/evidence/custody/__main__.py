"""Runs the custody record's command line: `--write` or `--check`."""

import sys

from benchmarks.evidence import custody

sys.exit(custody.main())
