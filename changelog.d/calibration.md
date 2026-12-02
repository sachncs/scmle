* **C3 calibration covers the sequential, online and bound surfaces it listed as not measured.**
  Twenty-one scenarios join the simulation-based calibration registry, in
  `benchmarks/evidence/worlds.py`: the bootstrap interval for
  mae, r2, log loss and accuracy; the DiD event-study coefficients and their
  joint Wald test, and the relative-magnitudes set under a linear
  differential trend; the RD effect at each bandwidth multiple; hierarchical
  and continuous-treatment parameter intervals; the sequential-IPW
  sustained-treatment contrast; e-LOND, LORD++ and SAFFRON FDR; the betting,
  mixture, confidence-sequence and comparison monitors; the anytime bound;
  the conditional leakage test; and the screen's skill and purity bounds.
  The skill bound is judged against the population skill of the fold fits
  it bootstraps, not the oracle R^2, which the cross-fitted skill falls
  short of.
  `NOT_MEASURED` keeps only bootstrap metrics beyond those four, multiclass
  log loss and block resampling. A `Rate` built with `exact=False` records
  `promise: bound` for guarantees that are one-sided by construction (Ville,
  FDR, worst-case sets, Clopper-Pearson); a conservative rate there is
  `accepted` and reported apart in the summary, while a liberal one still
  fails. The stored `calibration.json` is stale until it is rewritten.
