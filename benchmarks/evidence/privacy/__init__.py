"""C18 evidence: models that leak their training rows are caught.

The registered analysis is docs/preregistration/c18.md, written before
this package. `plants` holds the personal-data and released-table
families the planted-defect generator (`benchmarks.evidence.planted`) does
not; `studies` builds the registered studies from `acceptance.toml` and
decides them; `runner` is the command line:

    python -m benchmarks.evidence.privacy --smoke
    python -m benchmarks.evidence.privacy --write [--validation]

`--smoke` runs a few seeds of every study on the development stream and
writes nothing; `--write` runs the registered seed count and writes
`benchmarks/evidence/privacy.json`, on the development stream unless
`--validation` opens `privacy.validation` for the registered run.
"""

import logging

logger = logging.getLogger(__name__)
