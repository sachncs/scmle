* **The shared-file requests of this wave are merged: `scmle backtest` is reachable, a boosted classifier no longer loses a one-row class to its stopping holdout, and a cohort split discloses its thin classes.**
  `scmle backtest` is registered in the command table (and listed in
  `docs/CLI.md`); before, only direct callers of `training.Backtest`
  reached it. The early-stopping wrapper (`early_stopping.Holdout`) keeps
  every row of a class below `MIN_CLASS_COUNT_TO_STRATIFY` rows in training
  and stratifies the holdout on the other classes, so the booster learns
  every class the cross-validation scorer expects. Before, one such class
  turned stratification off, and the holdout could take that class's only
  row (LightGBM then failed with "y_true and y_prob contain different number
  of classes"). With no class that small, the split is unchanged. A
  cohort-grouped split (`rows.Cohorts`) adds the thin-class notes that
  `Splitter.support` returns to its manifest instead of dropping them.
  `scripts/structure.py` counts an all-caps name as one word unless an
  inner underscore joins it (`KEYS` is one word, `DROP_COLUMN` is two), so
  `compound_attributes` falls from 1059 to 663 and `scripts/rename.py`
  accepts one-word all-caps new names. `rename.py` also skips a listed file
  deleted during its run. Breaking: `scmle.api.project.Modality` needs
  `experimental_opt_in=True`; the site's snippets and
  `docs/API_STABILITY.md` now say so.
