* **The test-set, lease, trace and schema fixes of this wave are wired through their gates, models and evidence harnesses.**
  A stage enrolled under plugin kind `stages` that mints, binds or opens
  the locked test set is now refused at a registered gate,
  `split.enrolled`; the fault measurement reaches `split.resident.*` and
  `vault.*` through a stage passed with `Orchestrator(stages=...)`, which
  is not confined. The red-team attempts that were known bypasses
  (journal edits, spent confirmation sets rerun elsewhere or forgotten, a
  trusted keyless checkpoint, the plugin peek) are now blocked at their
  gates and no longer carry a defect. The C7 lease model follows the code:
  release stores the lease expired with its fence kept, and each grant
  carries a unique token, so the model finds no reused fence, refused
  holder or interleaved writers. A new run never takes the id of a run
  whose custody journal or head remains (`Workspace.create`). Before the
  first trial the time reserve is refitted to the preparation actually
  measured, so an overrun shrinks the elastic reserve down to its floor
  instead of closing the trial window. `scmle.pipeline.services` imports
  again on Python 3.11 to 3.13 (a field named `capabilities` shadowed the
  module in its own annotation); `scmle.evaluation.diagnostics` still has
  the same fault (`Diagnostic.tasks`). Breaking: a model schema keeps a
  categorical level seen fewer than five times only as its keyed token,
  with the key in `schema.salt` (`Interface.admits` matches either form);
  serving's warm-up record never sends a token. Breaking: a bundle traces
  (`scmle trace`, `replica.rebuild`) only when its manifest records a
  clean source tree; a dirty, unknown or missing `tree` fails the commit
  link. The C1 scorecard reads its registration and certificate clauses
  from the fault measurement, and C12 reads its planted clause from the
  guarantee audit. `benchmarks.registry` raises `InputError`.
