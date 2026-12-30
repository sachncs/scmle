"""Workflow stages.

Each `Stage` subclass owns one state of the run lifecycle and implements
`execute`; the orchestrator treats them uniformly. Because stages read
their inputs from the run's board (`engine.Board`) and return their
products, the ingest/profile prefix is reused for the side-effect-free plan
preview.
"""

import logging

logger = logging.getLogger(__name__)
