* **The C3 statistics evidence compares a skill the screen left unfitted by its tie bound, and never passes a NaN product.**
  On "breast_cancer with plants" the planted `copy` column's skill has a
  tie bound (`fitting.reach`) of 0.9405, under the 0.95 skill ceiling, so
  the screen does not fit it. It reports the bound as `Finding.cap` and
  a NaN statistic, as documented. The harness read `Finding.statistic`
  without checking `cap`, so it compared that NaN with the references'
  fitted 0.9366 and recorded the one out-of-tolerance comparison.
  For a capped finding the harness now compares `|cap`, which `scratch`
  recounts pair by pair and `sklearn` from a contingency table. It also
  compares `|bounded`: the references check that their fitted skill
  lies at or below the cap and the cap at or below the ceiling. With
  that, all 179 comparisons of the case agree within 1e-08. The capped
  finding no longer has a `|statistic` key, because the product computes
  none. Breaking: `statistics.error` now treats any NaN product as
  infinitely far from its reference, a NaN reference included. A NaN
  product can never count as within tolerance.
