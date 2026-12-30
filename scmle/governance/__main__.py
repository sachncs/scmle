"""Starts the test-set vault: `python -m scmle.governance ADDRESS`."""

import logging

from scmle.assurance.custody import vault

logger = logging.getLogger(__name__)

logger.debug("test-set vault worker starting")
vault.Worker.attach().serve()
