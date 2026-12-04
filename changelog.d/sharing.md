* **The phase 6 lanes' shared-file edits are merged: refusal callers, the demo's fail-fast readiness, `Project`'s signature and stored field names in messages.**
  Every caller of the split refusal package now imports its submodules
  (`refusal.cache`, `openml`, `simulation`, `roster`, `trial`), so
  `benchmarks.evidence.faults`, `leakage`, `budget`, `custody` and
  `reading` import again; the faults' binary table stays OpenML 29.
  `refusal.main(["--task", ...])` restores the caller's logging and
  warnings after the run, so a test that calls it in process keeps its
  log records. Breaking: `rehearsal.demo.client.settle` stops as soon as
  `/readyz` reports the `failed` phase and takes `seen` for the last
  `/readyz` body; `unready(process, reason)` stops the service before
  reading its stderr (it used to block on a live service until the
  timeout) and its message is `not ready: <reason>; stderr tail: <tail>`.
  The halt wait (`HALT_SECONDS`, 15 s), poll timeout (`POLL_SECONDS`, 2 s)
  and poll interval are named with their basis, and `stages.serve` and
  `stages.corroborate` record the `/readyz` reason (and, for the golden
  service, the stderr tail). `inspect.signature(Project)` and `help()`
  show `Project`'s parameters again instead of `(*args, **options)`.
  Messages name `data.time` and `data.group`, the stored fields, not
  `data.time_column` and `data.group_column`. `predict_survival` is exempt
  from the compound-name count (survival scorers call it by name). The
  public API snapshot tracks `scmle.pipeline.kinds.dossier` (`Curation`,
  `Curator`, `Extension`) and `scmle.serving.modality.Scorer`.
