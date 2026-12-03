* **The executor's lease class is back under the class limit, and the confirmation register and stage confinement drop their loose dicts.**
  `scripts/structure.py` had gone over budget (one class over 300 lines,
  seven new `dict[str, Any]` annotations). The lease heartbeat (`pulse`,
  `beat`) moves out of `executor.leases.Leases` into its own class,
  `executor.heartbeat.Heartbeat`, which `Steps` now extends; the executor's
  behaviour is unchanged. A confirmation register entry (`usage.Register`)
  is typed as text fields (`dict[str, str]`), and `defaults.confine` copies
  an enrolled stage's attributes directly (`defaults.transfer`) instead of
  returning them as a loose dict. Breaking: `Leases` alone no longer has
  `pulse` and `beat` (use `Heartbeat` or `Executor`), `defaults.state` is
  replaced by `defaults.transfer`, and a register entry that is not a JSON
  object of text fields naming its run is now refused as unreadable, so the
  set is treated as spent (fail closed).
