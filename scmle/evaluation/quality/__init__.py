"""Data quality, labels and leakage: the holistic tests of section 2.11.

The holistic tests of plan/research/ml_testing.md section 2.11 (and the
embedding slices of 2.12) that ask whether the data the model learned from
can be trusted:

* `leakage`: the run's leakage screen, read per mechanism, as the
  contamination (K5), target leakage (K6) and preprocessing leakage (K7)
  verdicts; nothing is screened again;
* `checks`: the schema and constraint gate (K1) and the label-noise check
  (K2) of the run, read from the dataset profile;
* `labels`: test-set label errors and how they move a ranking of
  candidate models (K3, opt-in);
* `strata`: hidden stratification within a class (K4, opt-in) and
  high-error regions of an embedding space (L3, opt-in).

Each test is a `scmle.evaluation.holistic.probe.Probe` registered under
its catalogue id.
"""

import logging

logger = logging.getLogger(__name__)
