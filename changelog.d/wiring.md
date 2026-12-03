* **Shared-file edits of this wave: tests run against certificates they write themselves, custody counters stay out of the caller's state folder, the planner prices the boosted committee, and the modality lifecycle raises scmle errors.**
  `tests/conftest.py` loads `tests.support_certificates`. The framing,
  decision-threshold, loop and baseline-charter tests now opt in to the
  `certified` fixture instead of reading the shipped certificate stores,
  which are stale on the current code. The autouse fixture also points
  `SCMLE_CUSTODY` at the test's own folder: test runs had left hundreds of
  rollback counters in `~/.local/state/scmle/custody`. `f11_certify` and
  `loop_certify` now store each gate's `method_hash` (A1 and A1c from
  `threshold.fingerprint()`, H1 and H2 from `warrant.fingerprint()`), which
  their readers compare. The shipped stores show this only once they are
  certified again. `rules.outlasts` prices a small boosted classifier
  as its `classical.MEMBERS` fits (`rules.committee`, new `members`
  argument of `budget.boosted`). Before this, a default trial on a table
  whose folds hold at most `classical.COMMITTEE_ROWS` rows was
  underestimated fourfold. `profiler.withhold` now takes one column's
  `top` and returns the kept levels and the number withheld, and the
  journal's error details are typed. `scripts/structure.json` ratchets
  down to `bare_raises` 0, `value_catches` 165, `compound_functions` 639
  and `compound_attributes` 1059. Breaking: `profiler.withhold(statistics)`
  becomes `profiler.withhold(top) -> (kept, withheld)`. The modality
  lifecycle raises `errors.ConfigError` for a wrong stage order,
  `errors.InputError` for an explanation over no rows and
  `errors.ArtifactError` when a package does not reproduce its predictions
  or accepts a tampered copy, in place of bare `RuntimeError` and
  `ValueError`.
