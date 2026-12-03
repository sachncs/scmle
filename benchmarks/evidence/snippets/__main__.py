"""Runs the snippets command line (`--list`, `--report`, `--write`)."""

import sys

from benchmarks.evidence import snippets

sys.exit(snippets.main())
