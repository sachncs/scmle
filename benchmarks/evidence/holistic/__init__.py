"""C20 evidence: no silent cell in the coverage matrix, and a reconciled card.

docs/preregistration/c20.md registers the claim; this package is its
grading script. Part A draws planted projects at the verdict level over
every registered probe and checks the coverage matrix (N1), the
multiplicity record and the card reconciliation (N2) against the
registered specification. Part B runs real probes on planted problems and
checks that the matrix carries their verdicts faithfully.

Modules:

* `catalogue`: imports every R1 probe package and snapshots the registry.
* `population`: `Generator`, one planted project and its clean twin per
  seed.
* `card`: `Writer`, the faithful card, and one `Planted` card kind per
  registered defect.
* `specification`: `Specification`, the expected cells and refusals, and
  `Reference`, the Holm and BH reference adjustments.
* `carry`: `Carrier`, the end-to-end projects of Part B.
* `rows`: one `Row` per deciding row of the registration.
* `study`: `Study`, which runs both parts and writes `holistic.json`.

    python -m benchmarks.evidence.holistic --smoke
    python -m benchmarks.evidence.holistic --write
"""

import logging

logger = logging.getLogger(__name__)
