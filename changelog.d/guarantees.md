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
