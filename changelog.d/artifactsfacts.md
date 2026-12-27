* **Breaking: run results predict and export through their bundle, and replay facts are a record.**
  `Run.save`, `Run.predict`, `Run.predict_proba` and `Run.explain` only
  forwarded to the bundle and are removed: call `result.bundle.save`,
  `result.bundle.predict`, `result.bundle.predict_proba` and
  `result.bundle.explain`. `Run` is built with keywords only.
  `scmle.artifacts.reproducibility.reread` is `Facts.read`, which returns
  a frozen `Facts` record (`encode`/`decode` give the old dict, whose
  `parameter_estimation` key is the `estimation` field); `compare` is
  `Facts.compare`, `admit` and `identify` are `Facts.admit` and
  `Facts.identify`, and `judge` is `Comparison.judge`, whose
  `tolerance_std` argument is now `tolerance` (default `TOLERANCE`, was
  `DEFAULT_TOLERANCE_STD`). `explanation_report.pretty` is
  `Renderer.pretty`, and `Renderer.document` takes keyword arguments
  (`method` and `links` were `method_name` and `evidence_links`).
