"""Runs the demo's command line: ``python -m scmle.rehearsal.demo``."""

import sys

from scmle.rehearsal.demo import command

sys.exit(command.Action.main())
