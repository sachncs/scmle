"""In-memory preparers: one per built-in modality, each bound to its dataset.

A preparer (`prepared.Preparer`) holds its curated samples in memory and
turns them into a bounded feature matrix, which `prepared.Table.tabulate`
makes into the rows the shared engine trains on. The kinds of the same
modalities (`kinds.document`, `kinds.image` and the rest) read files from
disk instead.
"""

import logging

logger = logging.getLogger(__name__)
