* **The modeling page's estimation examples and the README's Conventions block run as written.**
  Five Python examples on the modeling page still passed the keywords of an
  older API and failed with `TypeError`: `Estimand(feature_names=...)` is now
  `features`, the longitudinal and sequential `Estimand(subject_identity=...,
  timestamp=...)` are `subject` and `time`, and `Config(confidence_level=...,
  maximum_weight=..., cluster_name=..., treatment_position=...,
  continuous_weight_cap=...)` are `confidence`, `weight`, `cluster`,
  `treatment` and `cap`; the project example read `result.run_dir`, now
  `result.directory`. The prose names `slope` and `folds` for the same
  reason. The README's Conventions block now clones the repository before
  running commands that need a checkout, and says the full suite and the
  benchmarks take a long time. `tests/docs/test_doc_merge.py` runs the four
  estimation examples and checks the other two.
