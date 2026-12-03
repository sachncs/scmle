* **A class no split can score no longer refuses a multiclass table**
  A class with fewer than `MIN_SCORED_ROWS` (7) rows cannot reach the five
  test rows its score needs while keeping two for training, under any split.
  The stratified strategy now gives such a thin class exactly
  `THIN_TEST_ROWS` (1) test row and keeps the rest for its folds. The split
  passes when the class is then in the test rows and in every validation
  fold, and has `MIN_STRATUM_ROWS` (2) rows in every training fold. That
  last condition matters because a fit's own holdouts (early stopping,
  calibration) stratify only classes of two rows and could otherwise drop
  the class. Every model that learns the class can then be scored wherever
  it predicts it. A manifest note says its per-class score is not evidence.
  Before, the test-support gate refused the whole table. A thin class needs
  `MIN_CLASS_ROWS` (4) rows for this. A thinner one still refuses: one row
  with `cannot stratify` as before, two rows at the fold or test-support
  gate as before, and three rows at the test-support gate, with the parts
  too thin in it listed in `details["absent"]`. The split also still
  refuses when fewer than `MIN_SCORED_CLASSES` (2) classes reach the test
  minimum (for example a binary target with six positives), and when a
  split leaves short a class that has enough rows to be scored. Breaking:
  `Splitter.support` returns its notes as a list instead of `None`.
