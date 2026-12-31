"""Runs the demo's command line: ``python -m scmle.rehearsal.demo``."""

import logging
import sys

from scmle.rehearsal.demo import command

logger = logging.getLogger(__name__)

sys.exit(command.Action.main(sys.stdout))
