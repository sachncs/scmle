* **The leakage screen scales with width: an exact family prefilter, a record test that sorts once, and per-column work without writing every row as text.**
  The family now leaves out every column whose skill is bounded at or
  below the skill ceiling under every pairing with the target
  (`screen.pairing.peak`). The bound reads only the column, the folds and
  the class counts, which no permutation changes, so the family is chosen
  before the pairing is seen. The permutation p-values of its members stay
  exact and the Benjamini-Yekutieli step keeps its level. A column left out
  cannot be a suspect, and its design still serves the rest of its table
  (`rival`). On Internet-Advertisements 28 of 1,558 columns stay, and the
  permutations needed fall from 247,058 to 2,297. On OpenML 1457, 1,127 of
  10,000 stay and the need falls from 1,957,521 to 171,588, still above
  `MAX_PERMUTATIONS`. Arcene's family falls from 14,480 to 9,854.
  The target-mean test (`records.runs`) skips every order whose share
  `ordering.floor` bounds at or above the share expected along an
  unrelated order. It counts the rest exactly from a (key, value) table or
  one sort of the shared key order (`ordering.shares`), and its groupings
  equal those of the sort-per-order code. Bioresponse's record test took
  63 s and now takes 3.6 s.
  `fitting.basis` builds indicators straight from the values, and
  `spelling.recode` spells only distinct values, or for a number only the
  values a class's text reads as. The designs and codes are unchanged.
  Breaking: `settings.prepare(columns, fitted, ways, records)` takes column
  counts by kind and the record test's three counts (`records.assess`).
  `COLUMN_SECONDS` is 1.1e-3, and the new `TEXT_SECONDS` (5.8e-3) and
  `GAP_SECONDS` (7.1e-3) price free text and columns with gaps. The record
  rates are `ORDER_SECONDS`, `RECORD_SECONDS` (1.5e-8) and `TEST_SECONDS`.
  All were measured on 23 tables, with the derivation in `settings`.
  `planning.uncapped(pending)` drops its `names` argument.
  `Pending.outside` marks a design kept out of the family, and
  `Screen.family` counts only the family. `report.omit` adds a note naming
  how many columns were left out.
  At a 30 s budget `planning.foresee` predicts these seconds, before and
  after. Internet-Advertisements: 5.18 s before, 2.72 s after; it now
  screens (2.1 s CPU) and is no longer declined. Bioresponse: 62.6 s
  before, 8.4 s after; it is still declined at 30 s and screens at 60 s
  (5.8 s CPU, 8.2 s predicted). Arcene: 28.6 s before, 15.6 s after; it
  screens at 120 s (11.1 s CPU). OpenML 1457: 48.2 s before, 19.3 s after;
  it screens at 150 s (9.5 s CPU). No table's planted probe fitted what
  was left of its share.
  `screen.undercut(columns)` is `SCAN_SECONDS + columns x COLUMN_SECONDS`.
  It is the least `foresee` can predict from a table's shape. A column
  left out of the family is neither fitted nor tie-bounded, so a floor that
  charges every column a fit's `WAY_SECONDS` is no longer below the
  prediction. On Internet-Advertisements that floor is 3.61 s against
  2.72 s predicted, and the profiler's sure-decline price of 1.0 s at a
  20-24 s budget under-priced a scan that ran (1.6 s CPU at 20 s).
  The screen's fingerprint changed, so its certificates need
  re-certification.
