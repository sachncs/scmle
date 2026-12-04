* **C14 decides its rate on the split custody derives today, and its module is a package.**
  `refusal.tally` read the deciding split from the stored `custody.json`
  (`splits()`), so a record that lagged the catalogs changed which runs
  decided the rate: today's record still placed 7 real tables nowhere and
  53, not 59, in validation. `splits()` now derives the placement from the
  catalogs (`custody.assign(custody.catalog())`), as `withhold` already
  derives the seal from `custody.sealed()`; the real tables split 36 / 59 /
  59 across development, validation and acceptance. Breaking:
  `benchmarks/evidence/refusal.py` (2,164 lines) is now the package
  `benchmarks/evidence/refusal/`, every module under 800 lines: `openml`
  (`EXTRA`, `SUITE`, `FURTHER`, `COPIES`, `SEALED`, `SOURCES`, `PINS`),
  `simulation` (`simulate`, `spoil`, `plant`, `OVERRIDES`, `LABELERS`),
  `cache` (`fetch`, `table`, `cached`, `pinned`, `ROWS`, `CELLS`), `roster`
  (`Task`, `catalog`, `worlds`, `LAYOUTS`) and `trial` (`registry`,
  `locate`, `attempt`, `launch`, `BUDGET`, `TIMEOUT`, `ROOT`); the package
  keeps `tally`, `splits`, `withhold`, `measure`, `summary`, `problems`,
  `main` and `SECONDS`, `PARALLEL`, `DECIDING`. `CUSTODY` is gone. The
  hand-picked first-round tables are now data (`openml.FIRST`) and the
  planted defects `simulation.DEFECTS`, so `catalog` is no longer a
  290-line function; the catalog it builds is identical, task by task.
  `measure` hands its launch loop to `schedule`. Because those tables and
  defects (with their expected gates) are now module-level data, which a
  function's source does not include, `fingerprint()` hashes the whole
  `openml`, `simulation`, `roster` and `cache` modules: an edit to a planted
  task's expected gates or a table's target now makes `refusal.json` stale.
  The stored `refusal.json` is stale (its code hash) until rewritten.
