* **The boosted classifier's seed committee is limited by its work, not its rows alone.**
  Breaking: `scmle.pipeline.rules.committee(rows, columns, classes)` now
  takes the feature columns. `classical.Boosted` averages its `MEMBERS`
  seeds only when the extra fits of one default five-fold trial, priced at
  the upper-bound rate of the new `scmle.runtime.budget.grow` (one default
  boosted fit), take at most `classical.COMMITTEE_SECONDS` = 6 s, a tenth
  of C4's 60 s budget; the row limit `COMMITTEE_ROWS` still applies. Under
  the rows-only limit a wide small table such as Bioresponse (about 2,000
  fold rows x 1,776 columns) ran four fits per fold. The narrow binary
  tables the committee was measured on keep it; wide tables, and
  polish_companies_bankruptcy and taiwanese_bankruptcy_prediction (64 and
  94 columns), now fit once. The planner's estimate of the boosted trial
  (`rules.outlasts`) uses the same rule, through `classical.convene`.
  `Boosted.rounds()` returns each member's `n_iter_`. The class docstring
  now says that scikit-learn's fitted attributes belong to the first fit
  only, and that histogram boosting has no `feature_importances_`, so the
  product's permutation importances are the committee's.
