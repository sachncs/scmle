* **C7 no longer runs tables custody seals for stage D, and custody derives
  its seal from the catalogs.**
  Breaking: `benchmarks.evidence.budget.tables()` leaves out every C4 and
  C14 table whose source the custody assignment places in `acceptance`
  (`custody.sealed()`), so the real family is 36 tables (20 of 35 quality
  tasks, 16 of 31 `EXTRA` tables) instead of 66, and `PASSES` rises from 8
  to 9 (`ceil(299 / 36)`). `attempt` refuses a sealed table with
  `InputError`, and `problems` reports stored real runs on sealed tables:
  79 stored runs on 22 tables are flagged, so the stored C7 measurement is
  stale until it is rerun on the unsealed tables. `custody.sealed()` is
  computed from `custody.catalog()` (`custody.sources`), never from the
  stored record, so what C7 skips cannot drift from the catalogs;
  `custody.locate(task)` gives a quality task's source key. New tests fail
  while `custody.json` lists refusal tasks the catalog no longer has (8) or
  lacks a split for catalog tables (7: irish, japanesevowels, profb, scene,
  soybean, synthetic_control, waveform_5000); they pass once `custody.json`
  is rewritten with `python -m benchmarks.evidence.custody --write`.
