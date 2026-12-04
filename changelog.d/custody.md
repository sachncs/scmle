* **The C7 crash and C8 red-team harnesses follow the keyed custody journal, the per-user state folder and JSON-kept products.**
  Every C8 attempt now runs with its own scmle state folder
  (`$SCMLE_STATE`, also passed to its CLI calls). Before, the charter
  attempts shared the per-user confirmation register, so each was stopped
  by `confirm.single_use` before it reached `charter.verify`. The journal
  truncation and rechain attempts now name the control that stops them,
  `split.resident.anchor`. The rechain attempts also reseal the journal's
  head without a key, so they reach the rollback counter.
  `checkpoint_rechained` lists the anchor as defence in depth. In the C7
  crash harness, each run folder's children keep their state folder beside
  it, because the reference, controls and trials start the same
  deterministic run and used to share one counter. The executor's release
  kill point is `Leases.relinquish` (a release stores the lease expired,
  so there are 36 points, not 34). Kept stage products written as JSON
  are rebuilt and their digests checked. The stale-lease finding still
  stands and now shows as a changed `lock`. Breaking: the attempts
  `journal_truncated` and `journal_rechained` now attack the gate
  `split.resident.anchor`, not `split.resident.journal`.
