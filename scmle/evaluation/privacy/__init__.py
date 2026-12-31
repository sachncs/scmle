"""Privacy tests of a fitted model and of what a run releases.

Each test is a `scmle.evaluation.holistic.probe.Probe` registered under
its catalogue ids (plan/research/ml_testing.md section 2.7, G1 to G22):

- `membership`: loss-threshold (G1), ART black-box (G3) and label-only
  (G7) membership attacks, and the subgroup spread (G22).
- `quantile`: the quantile-regression membership attack (G6).
- `memorization`: the shared reference-model pool, with the calibrated
  (G2), LiRA (G4) and RMIA (G5) attacks, canaries (G8) and memorization
  scores (G15).
- `attribute`: attribute inference against an imputation baseline (G10)
  and closed-form GLM row reconstruction (G12).
- `audit`: multi-run (G13) and one-run (G14) epsilon lower bounds for a
  model that advertises differential privacy.
- `release`: k-anonymity and l-diversity (G21) and distance to the
  closest record (G19) of a released table.
- `pii`: personal data in feature columns, names and outputs (G20).
- `entity`: membership inference at the level of an entity (G9).
- `inversion`: model inversion of classes that stand for individuals
  (G11).
- `exposure`: the exposure of secret canaries (G16).
- `synthetic`: verbatim extraction against duplication (G17) and the
  singling-out, linkability and inference risk (G18) of a released table.
"""

import logging

logger = logging.getLogger(__name__)
