* **C1 faults evidence measures registration and certificate readers, and its renamed-field injections reach their gates again.**
  `benchmarks.evidence.faults` now measures the two C1 clauses it left out.
  `registration` plants a gate with no registry entry in a copy of the
  package and runs the registry check on it. It also reads the CI steps that
  run the check (`steps`). `readers` names, for each certificate store under
  `scmle/certificates`, the product modules that name the store in a string
  literal outside docstrings. `clause` gives each clause's verdict, and a
  document without them is `not measured`. Six injections had failed with
  "failed" instead of reaching their gates, because they used the
  configuration names from before phase 6 (`timestamp`, `group_column`,
  `leakage_attestations`, `Governor.started_at`). They now use the
  single-word names, and each fault is blocked by its own gate again:
  `admissibility.quarantine_all`, `split.temporal.*` and
  `train.first_trial`. The first measurement found five stores that no
  product code reads: f4, f11, framing, ingest and loop.
