"""Runs the command line as `python -m scmle`, the same as `scmle`."""

import logging
import sys

from scmle import cli

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    sys.exit(cli.Registry.main())
