* **C4: the histogram-boosting classifier averages a committee of seeds on small tables.**
  A single `hist_gradient_boosting` classifier fit stops on one random
  tenth of its rows, so its test score moved with the seed (ROC AUC sd 0.002
  to 0.012 on the binary validation tasks of `benchmarks.evidence.quality`).
  `classical.Boosted` now also fits `MEMBERS - 1` = 3 copies with other seeds
  when it stops early on a table of at most `COMMITTEE_ROWS` = 10,000 rows,
  and predicts their mean probabilities. Its `decision_function` is the log
  of that mean (log odds for two classes), so scikit-learn's ROC AUC and
  average precision scorers, which read raw scores first, and sigmoid
  calibration score the committee that ships, not its first fit. Piloted on
  the validation and development tasks only, never
  the acceptance ones: on the five binary validation tasks, product runs at
  the 60 s budget went from median gap 0.0047 with bootstrap upper bound
  0.217 (Is-this-a-good-customer at 0.217) to median 0.0032 and upper bound
  0.035. The four multiclass development tasks' log loss fell on every one.
  The stored `quality.json` is stale until it is rewritten. A pickled bundle
  from before has no `members_` and predicts as a committee of one.
  Breaking: `hist_gradient_boosting` classification predictions change, and
  a small table's default boosted trial costs about four fits.
