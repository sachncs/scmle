* **The leakage screen bounds a column's skill by its ties before fitting it, and leaves two-ended class flags out of the target-mean test.**
  `fitting.reach` bounds from above the within-fold AUC of any score of one
  column: rows of one value in one fold get one prediction, so a positive
  and a negative row sharing a value can only tie. A column (or pair) whose
  bound is at or below the skill ceiling is not fitted
  (`hypotheses.gauge(most=, ceiling=)`, `Pending.capped`); it draws no
  permutations and stays in the family, so every decision is the one the
  fitted statistic gave. Its bound is not an observed effect, so its
  `Finding` reports a NaN `statistic` (None in the report's JSON) and the
  bound in the new field `Finding.cap`; its ledger check records no effect
  (0) and names the bound in its null. `hypotheses.rival`
  fits a capped column's skill when its bound could make it the best other
  column. `records.candidates` no longer offers the target-mean test a
  column that holds only the two ends of the class indicators (a 0/1 flag):
  on any grouping constant in it, `S >= V`, so its precision cannot pass the
  ceiling. The time model follows: `settings.prepare(columns, fitted, ways,
  cells)` charges `WAY_SECONDS` only for fitted columns, and the new
  `settings.tying` charges the bounds (`TIE_SECONDS`, `TIE_WAY_SECONDS`,
  measured). Breaking: `prepare` takes the fitted count. OpenML 1457
  (10,000 word counts, 50 authors), declined for a 1800 s budget and so a
  false block under `leakage_policy='block'`, was predicted at 549 s of a
  270 s share and is now predicted at 45 s; it is screened and passes in
  106 s (its planted probe still does not fit: 10,000 columns need more
  permutations than `MAX_PERMUTATIONS`). Measured on every C2 case without
  `--write`: recall 67/70 before and after (missed: the planted duplicates
  on OpenML 1464, 1067 and 195), false blocks 6/159 before (1457 and 41146
  blocked, 1597, 40498, 41169 and 40685 refused by the split gate for
  classes under 7 rows) and 5/159 after; no other case changed. C2 is
  still not met. The shipped `screen_certificates.json` is stale (the code
  hash moved) and needs re-certifying.
