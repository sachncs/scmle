* **Serving, estimation, explanation and fault-drill code raises scmle errors, not bare built-ins.**
  `serving.parse` now raises `errors.InputError` (unknown fields, no records)
  and `errors.KindError` (wrong body, records or digest kind); the REML
  optimizer checks, cross-fitting reference folds, bootstrap replicate shape
  and sequential panel index raise `errors.InputError`; interaction ranking
  raises `errors.KindError`. Each subclasses the built-in it replaces, so a
  caller catching `ValueError` or `TypeError` still works. The unreachable
  invariant checks of `contracts.performance` and `evaluation.envelope.require`
  raise `errors.ScmleError` (category `internal`). The local fault drills now
  count only the rejection they expect (`errors.InputError`): a plain
  `ValueError` from a defect propagates instead of being recorded as a
  successful rejection.
  Breaking: `Executor.execute` of `rehearsal.local_faults` raises
  `errors.ReliabilityError`, not `RuntimeError` or `ValueError`, when a
  scenario handler fails or returns evidence other than its plan requires.
