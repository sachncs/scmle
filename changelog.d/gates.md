* **Every gate in the code is registered and injected again (C1), and the faults evidence is a package.**
  `benchmarks.registry` now counts a raise of an error built by a helper of
  the same module whose return annotation is `BlockedError` or
  `LeakageError` (`raise self.refuse(...)`), so the custody journal's gate
  (`split.resident.journal`, `Journal.read`) is no longer reported stale,
  and its head and line checks (`Journal.anchor`, `Journal.parse`) are
  found. `gates.toml` registers the eleven gates the check found
  unregistered, each with its pass, block and override text:
  `export.onnx.rows` (the 299-row floor, split out of the divergence gate),
  `forecast.origins`, `forecast.gather`, `geospatial.blocks`,
  `split.cohorts.purge`, `split.resident.anchor`, `split.resident.lines`,
  `split.spatial.columns`, `split.spatial.points`,
  `split.succession.labels` and `split.succession.partition`.
  `ingest.stage.run` now names the function that raises
  (`ingest_stage:synthesis`). Each new gate has a fault in both parts of
  the C1 evidence; the backtest gates have no real injection, because no
  run or command calls the backtest, and count against the claim. The
  divergence gate's fault is now a real divergence (a feature shifted past
  float32 resolution), since no held-out rows is the row floor's fault.
  Breaking: `benchmarks/evidence/faults.py` is now the package
  `benchmarks/evidence/faults/`, every module of it under 800 lines. `python
  -m benchmarks.evidence.faults` and the names that run and decide
  (`attempt`, `run`, `tally`, `clause`, `summary`, `problems`, `main` and
  the rest) are where they were. The injection tables moved to
  `faults.simulated.INJECTIONS` and `faults.public.REAL`. `absent`, `bind`
  and `Injection` moved to `faults.common`. `registration`, `readers`,
  `steps`, `PLANT` and `PLANTED` moved to `faults.criteria`. The stored
  measurement (`faults.json`) was measured with the old code and registry,
  so it reads `not measured` until it is written again.
