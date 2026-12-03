* **C12: every documented guarantee is linked, and a planted false statement fails CI.**
  The guarantees scan now finds 763 guarantees and links all of them (it
  found 25 unlinked at the start of this change). New tests in
  `tests/docs/test_doc_breadth.py` cover the shared splitter (copies,
  near-copies, declared groups and spatial blocks, and the time-ordered
  purge), grouped-temporal and spatial-block splits, bounded raster strips,
  piped video decoding, the experimental opt-in refusal and the geospatial
  test interval that resamples rows. Further tests in `tests/docs` cover
  the 408 on a slow body, refusal of bundles of formats 1 to 6 and of a
  member that names a missing class, and how C3 counts crashes and
  refusals. Three statements were false or only aspirations, and are
  corrected: a declared group with missing values is refused only under a
  time-ordered split with `unseen` entities, and otherwise ties nothing;
  the opt-in is `models.experimental`, which names models rather than
  families; and two lines on the modalities page now describe design aims
  instead of promising them.
  `benchmarks/evidence/guarantees.py` measures the third clause: it plants
  a false statement in a copy of every doc that holds a guarantee and
  records how many it flags (`summary(clause="planted")`). Its `--check`
  now fails when a guarantee is unlinked or a plant is not flagged, not
  only when the stored result is stale. Breaking: `guarantees --check`
  exits 1 on an unlinked guarantee.
* **C12: a mutation audit of 59 guarantee links, and the registration states what the scorecard reads.**
  `benchmarks/evidence/enforcement.py` audits the link sample the C12
  registration calls for: 59 links (the fewest that bound the
  non-enforcing share at 0.05 at `alpha`), drawn once with seed 12 and
  frozen in `benchmarks/evidence/enforcement.toml`, one probe per link.
  Each probe edits a copy of the working tree so the guarantee is false,
  then runs the linked test unedited and edited in fresh processes,
  without bytecode. Only a test that passes unedited and fails edited counts
  as enforcing. A missing, stale or lost probe, or a test that already
  fails, counts against the audit. The result is reported, since no
  acceptance variable decides it; `--write` stores `enforcement.json`.
  `docs/preregistration/c12.md` no longer says that the scorecard skips the
  planted clause or that there is no link audit. A new test runs the
  snippet runner end to end on one page and writes its `snippets.json` to a
  scratch path.
  First run (builder's probes, working tree of 2026-12-03): 44 of 59
  links enforcing, 14 not enforcing, 1 whose test already failed, so the
  audit does not pass. The not-enforcing links are a test that checks a
  different clause of its row (threat-model bundle loading, signature and
  loopback rows; tenant-isolation start refusal; service readiness),
  geospatial blocks that the test points do not exercise, and links whose
  test does not read the statement at all (BREADTH:85, c2.md Holm family,
  leakage attestation tier, image EXIF blocking, ingest artifacts, entity
  group column, vault binding check).
