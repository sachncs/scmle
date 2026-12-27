"""Transport-neutral incremental event ingestion contracts.

This package owns the semantics that every event source must provide: stable
event identity, ordered checkpoints, watermarks, late-data policy, duplicate
classification, and an atomic durable commit. It deliberately does not
import a broker or warehouse SDK. A transport adapter supplies available
events through ``Source``.

The package splits by concern: `timeline` (events, checkpoints, late-data
policies and batches), `evidence` (receipts, acknowledgements and state),
`sources` (the source contract and its adapters), `store` (the durable
`Ledger`) and `consumer` (the `Ingestor`).
"""

import logging

from scmle.data.readers.incremental.consumer import Ingestor
from scmle.data.readers.incremental.evidence import Ack
from scmle.data.readers.incremental.evidence import Acknowledgement
from scmle.data.readers.incremental.evidence import Consumption
from scmle.data.readers.incremental.evidence import Settlement
from scmle.data.readers.incremental.sources import Replay
from scmle.data.readers.incremental.sources import Source
from scmle.data.readers.incremental.sources import Stream
from scmle.data.readers.incremental.store import Ledger
from scmle.data.readers.incremental.timeline import Batch
from scmle.data.readers.incremental.timeline import Checkpoint
from scmle.data.readers.incremental.timeline import Event
from scmle.data.readers.incremental.timeline import IncrementalError
from scmle.data.readers.incremental.timeline import Lateness
from scmle.data.readers.incremental.timeline import Policy

logger = logging.getLogger(__name__)

__all__ = [
    "Ack",
    "Acknowledgement",
    "Batch",
    "Checkpoint",
    "Consumption",
    "Event",
    "IncrementalError",
    "Ingestor",
    "Lateness",
    "Ledger",
    "Policy",
    "Replay",
    "Settlement",
    "Source",
    "Stream",
]
