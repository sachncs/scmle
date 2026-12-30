"""Runs the command line as `python -m scmle.cli`."""

import logging
import sys

from scmle import cli

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    sys.exit(cli.Registry.main())
