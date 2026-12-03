* **Breaking: a custody journal put back to an older copy is refused as rolled back.**
  Every append to `<runs>/custody/<run>.jsonl` now also moves a monotonic
  counter (line count and last digest, sealed like the head) kept outside
  the runs folder: in `$SCMLE_CUSTODY`, else `custody` under the scmle state
  directory (`$SCMLE_STATE`, else `$XDG_STATE_HOME/scmle`, else
  `~/.local/state/scmle`), filed under the digest of the journal's first
  line so it follows a moved runs folder. Restoring an older, consistent
  `.jsonl` and `.head` pair leaves the chain below its counter, and
  `Journal.read` (so `Journal.admit`) raises `BlockedError` "rolled back
  below its counter". A forged, malformed or unreadable counter is refused.
  With a signing key a missing counter is refused too (fail closed), so a
  keyed journal written before this change, one whose counter folder moved,
  or one whose process crashed between its first line and its counter cannot
  be resumed. Without a key the guarantee is weaker: a plain restore is
  still refused while the counter remains, but a missing counter is
  accepted (keyless journals written before this change keep working), and
  a recomputed chain gets a new first digest and so a fresh counter.
  `Journal` takes a `location` for the counters' folder; `journal.seal`,
  `journal.store`, `journal.Counter` and `journal.Record` are new. Rolling
  back the journal and its counter together is still not detected.
