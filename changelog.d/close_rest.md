* **Single-word names in the remaining packages, phase 6 close (lane close-rest).**
  Breaking: `scripts/renames/close_lanerest.toml` is applied. 93 names
  change, with no aliases: 6 classes (`cli.ProjectCommand` is `Builder`,
  `contracts.metrics.PositiveLabelMetric` is `Binary`, the resampling
  wrappers `ResamplingClassifier` and `PreprocessedResamplingClassifier` are
  `Resampled` and `Preprocessed`, `IterativeImputation` is `Iterative`,
  `PlainSmote` is `Classic`), 56 functions and methods (the CLI
  `run_<action>` handlers take the action's name, `list` is `tabulate`,
  `model-digest` is `digest` and `verify-record` is `audit`; the
  `storage.conformance` checks, `provenance.file_digest` is `fingerprint`,
  ...) and 31 attributes (the `Blueprint` column fields such as
  `group_column` are `group`, `Portrait.risk_findings` is `risks`, the
  `experiments.Precedent` fields, `base.Budget.max_cost` is `ceiling`,
  `base.Ticket.job_id` is `identifier`, ...). The full list is in
  `docs/RENAMES.md` under "Name renames". CLI commands, flags and stored
  keys are unchanged (the job record still writes `max_cost`, a profile
  still writes `findings.risk`). `BUNDLE_FORMAT` goes from 9 to 10 because
  the renamed preparation classes are pickled in a bundle; `Bundle.load`
  refuses a format 9 bundle with the existing message: retrain and save it
  again. Pinned API: `tests/fixtures/public_api.json` regenerated, migration
  note in `docs/API_STABILITY.md`.
