* **Single-word names in `scmle.pipeline`, `scmle.runtime`, `scmle.workflow`, `scmle.operations` and `scmle.monitoring`, phase 6 close (lane close-pipeline).**
  Breaking: `scripts/renames/close_lanepipeline.toml` is applied. 31 names
  change, with no aliases: 7 functions and methods
  (`labels.is_matured` is `matured`, `Screening.enforce_leakage_policy` is
  `enforce`, `Inspection.leakage_screen` is `screen`,
  `resource_observation.observe_memory_gb` is `memory`, ...) and 24
  attributes, with the constructor keywords that set them: the monitor
  `Thresholds` (`psi_high` is `high`, `performance_tolerance` is
  `tolerance`, ...), `continuous.Policy` (`min_outcomes` is `outcomes`,
  `max_age_days` is `staleness`, `cooldown_batches` is `cooldown`), the
  lifecycle `Cadence`, `Trigger`, `Outcome` and `Verdict` (`rolled_back` is
  `reverted`, ...), `recovery.Fault`, `spool.Spool` (`batch_size` is
  `size`), the lifecycle `Plan` and `definition.Schedule`
  (`interval_seconds` is `interval`, `max_catch_up` is `burst`, ...). The
  full list is in `docs/RENAMES.md` under "Name renames". Stored keys are
  unchanged: a workflow still writes `interval_seconds`, `start_epoch`,
  `catch_up` and `max_catch_up`, recovery still writes `local_limits` and
  `cloud_needs`, and no bundle or checkpoint pickles a renamed name, so
  `BUNDLE_FORMAT` stays 9. Pinned API: `tests/fixtures/public_api.json`
  regenerated, migration note in `docs/API_STABILITY.md`.
