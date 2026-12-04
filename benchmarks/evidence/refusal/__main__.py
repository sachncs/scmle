"""Runs the refusal measurement's command line (`--write`, `--check`)."""

import sys

from benchmarks.evidence import refusal

sys.exit(refusal.main())
