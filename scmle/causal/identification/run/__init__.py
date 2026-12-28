"""Runs a chartered causal analysis end to end.

Order: select (a function of the charter), diagnose the design and fit frozen
nuisances on `X`, estimate on `C` once, run the pre-registered falsification
battery and the replication, assess sensitivity, and tier the claim.
`analysis.Identification.identify` receives `X` and `C` as frames; opening `C`
through the custody vault exactly once is the caller's job
(`scmle.causal.claim`), and nothing in this package reads `C` before the
estimate step or refits anything on it.

Outputs are five JSON-ready documents, named in `documents.DOCUMENTS`. A claim
is `not_identified` (and no estimate is printed) when no strategy is eligible,
when the overlap gate fails with no trimming declared, when trimming leaves
too few rows, or when the regression-discontinuity density check rejects on
`X`.

Single-treated-unit synthetic control has nothing to hold out: it runs on `X`
and its tier is capped at `attested`.
"""

import logging

logger = logging.getLogger(__name__)
