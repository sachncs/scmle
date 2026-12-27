"""Leakage-aware splitting: strategies, immutable manifest, sealed test set.

Row identifiers are positional indices into the ingested frame. Each
strategy in `splits` (`splits.Random`, `splits.Group` ...), `temporal`
(`temporal.Chronology`, `temporal.Rolling`, `temporal.Succession`) and
`spatial` (`spatial.Tiling`) owns one validation protocol;
`Splitter` selects and applies it. The test partition lives behind a
`lockbox.Lockbox`, which opens exactly once, with the token the
orchestrator issues after selection.
"""

import logging

from scmle.data.splitting.splitters import lockbox
from scmle.data.splitting.splitters import splits
from scmle.data.splitting.splitters.lockbox import Lockbox
from scmle.data.splitting.splitters.partitions import Fold
from scmle.data.splitting.splitters.partitions import Manifest
from scmle.data.splitting.splitters.partitions import MIN_FOLDS
from scmle.data.splitting.splitters.partitions import MIN_ROLLING_FOLDS
from scmle.data.splitting.splitters.partitions import MIN_ROLLING_TRAIN
from scmle.data.splitting.splitters.partitions import MIN_STRATUM_ROWS
from scmle.data.splitting.splitters.partitions import Partition
from scmle.data.splitting.splitters.partitions import Partitioner
from scmle.data.splitting.splitters.partitions import Split
from scmle.data.splitting.splitters.splits import Multilabel
from scmle.data.splitting.splitters.splits import Preset
from scmle.data.splitting.splitters.splitter import Splitter
from scmle.data.splitting.splitters.splitter import TASK_STRATEGIES
from scmle.data.splitting.splitters.temporal import Chronology

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_FOLDS",
    "MIN_ROLLING_FOLDS",
    "MIN_ROLLING_TRAIN",
    "MIN_STRATUM_ROWS",
    "TASK_STRATEGIES",
    "Chronology",
    "Fold",
    "Lockbox",
    "Manifest",
    "Multilabel",
    "Partition",
    "Partitioner",
    "Preset",
    "Split",
    "Splitter",
    "lockbox",
    "splits",
]
