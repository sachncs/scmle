"""Runs C18: `python -m benchmarks.evidence.privacy --smoke` or `--write`."""

import sys

from benchmarks.evidence.privacy import runner

sys.exit(runner.Runner().main())
