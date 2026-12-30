"""Holistic performance probes: is the model good enough, and good for what.

Each module holds `holistic.probe.Probe` subclasses for the correctness,
data and reproducibility rows of plan/research/ml_testing.md section 2:

- `heldout`: A1, the held-out metric with its interval held to a declared
  floor, and K8, the random-split against grouped or time-split score gap.
- `baseline`: A2, superiority over a trivial reference by a paired
  bootstrap (DeLong for ROC AUC, Diebold-Mariano for a series), with a
  simple linear reference reported beside it.
- `underspecification`: M1 and M2, determinism and the spread across
  seeds, and A4, the knife-edge of the tuned hyperparameters.
- `efficiency`: M3, latency quantiles with exact order-statistic bounds,
  throughput, peak memory, size, and a declared energy estimate.

Slice discovery (L1, L2) and test adequacy (A8) live in
`scmle.evaluation.slicing`; per-feature value against shadow columns
(A3/H17) is `scmle.explainability.faithfulness.Value`.
"""

import logging

logger = logging.getLogger(__name__)
