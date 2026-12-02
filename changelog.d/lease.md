* **Breaking: run lease fences rise across release, and each grant carries a unique token.**
  `Leases.relinquish` used to delete the lock, so the next executor took the
  run afresh at fence 1 and was refused by the record a fence-2 holder had
  written; and two executors sharing an owner name could take each other's
  lease for their own and write interleaved. A released lease is now stored
  expired (`leases.RELEASED`) with its fence kept, by compare-and-swap, so
  the next grant is one higher than every grant before; and each grant writes
  a fresh `token` into the lease that `hold`, `renew`, `relinquish` and every
  fenced write check alongside owner and fence. The lock object of a run is
  no longer removed on release; `scan` still skips it as expired.
