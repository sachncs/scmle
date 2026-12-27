"""General-purpose dataset curation and catalog evidence.

This package observes caller-owned data before modelling.  It deliberately
stops at data understanding: it does not infer a task, select a model, or
claim that an arbitrary modality is supported for training.

The classes in `__all__` keep ``scmle.data.catalog`` as their module, which
the public API snapshot records in `Catalog`'s signature. The package splits
by concern: `canon` (canonical JSON and digests), `identity` (sources and
digests), `evidence` (schema, missingness, duplicate and label summaries),
`inspection` (the data observers) and `manifest` (`Catalog`).
"""

import logging

from scmle.data.catalog.evidence import Duplication
from scmle.data.catalog.evidence import Field
from scmle.data.catalog.evidence import Labeling
from scmle.data.catalog.evidence import Missingness
from scmle.data.catalog.identity import Source
from scmle.data.catalog.manifest import Catalog

logger = logging.getLogger(__name__)

__all__ = [
    "Catalog",
    "Duplication",
    "Field",
    "Labeling",
    "Missingness",
    "Source",
]
