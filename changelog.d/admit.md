* **Admission gives a leakage screen that may run what the minimum run spares, and the run holds the screen to that price.**
  Wave 8 lowered the screen's least predicted work, so on many wide
  tables a screen that used to surely decline now runs. Admission still
  charged such a screen its full share (15 % of the budget), and
  Internet-Advertisements was refused at 30 s: the minimum run was
  estimated at 30.6 s, though its screen predicts 2.72 s and took 2.12 s.
  `profiler.sift` now prices a screen that may run as the smaller of its
  share (or `screen.bound`) and what preparation, the first honest trial
  and the reserve's floor leave it (`profiler.spare`). The price never
  drops below the screen's least scan. A table that cannot spare that
  least scan is still priced at the share and refused, rather than
  admitted with a screen squeezed until it surely declines.
  The screen stops only at its own limit, so a lower price is a real
  bound only if the run enforces it. `profiler.allot` reads the same
  price at the profile (at the whole data's rows, never fewer than were
  labelled). `profiler.sieve` then runs `screen.vet` at that allotment, and
  a report declined for its work limit names the allotment and the run's
  own budget. Internet-Advertisements is admitted at 30 s, and its screen
  runs in its 3.86 s allotment. Bioresponse is still refused: the run
  spares its screen 0.70 s, under its 2.58 s least scan.
  A sure decline was priced at `SCAN_SECONDS` (1 s). But it reads every
  column before declining, and arcene took 1.53 s. It is now priced at
  `profiler.dismiss`: `SCAN_SECONDS` plus 2.3e-4 s per column plus
  2.4e-5 s per column for each class, fitted on synthetic declines of up
  to 8,000 columns and 26 classes. `profiler.declines` tells whether a
  shape surely declines. The screen measurements in
  `tests/unit/test_refusal.py` were remeasured on 2026-12-04, because six
  tables that had declined now run.
  `spare` and `Reserve.minimum` add the same parts in different orders,
  and `Reserve.admit` compares with no tolerance. A squeezed screen's
  minimum run could therefore round a few 1e-15 s above the budget and be
  refused (2,000 x 3,000 regression at 38 s: 38.00000000000001 s).
  `spare` now leaves `profiler.SLACK`, one microsecond, below the budget,
  far above the rounding of fewer than 16 terms under 1e7 s.
