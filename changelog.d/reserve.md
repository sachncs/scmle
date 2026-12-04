* **The reserve's bootstrap no longer charges a per-column cost.**
  `budget.bootstrap` priced each resample at 7.6e-6 s per feature column,
  a model fitted before the diagnostic cached its predictions; a resample
  now scores the cached predictions and never touches the columns. The
  reserve uses the diagnostic's own per-resample model
  (`evaluation.bootstrap`, with its 1.5 envelope) plus a new `predict`
  term for the two cached predictions. The least bootstrap held in the
  floor drops from 15.3 to 0.2 s on arcene (10,000 columns) and from 3.1
  to 0.7 s on Bioresponse; christine is now admitted at 30 s. On many
  classes the measured class term makes it larger than before (isolet,
  26 classes: 1.4 to 3.4 s). The floor's refit and package parts are
  still budget shares.
