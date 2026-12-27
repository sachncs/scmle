"""Starts the PyTorch worker: `python -m scmle.models.deeplearning ADDRESS`."""

import logging

from scmle.runtime import worker

logger = logging.getLogger(__name__)

worker.Worker.main()
