* **The qwk metric counts an absent ordinal level in the distance between levels.**
  `ordinal.quadratic_weighted_kappa` passed no labels to sklearn, which then
  indexed only the observed levels: when a middle level was absent from both
  the truth and the guess, every miss across it shrank by one step and qwk
  came out too high (0.816 against 0.787 on a five-level sample with level 1
  absent). It now scores over the full declared level set, by default every
  rank from the lowest to the highest observed, and takes an optional
  `levels` argument; it matches `cohen_kappa_score(weights="quadratic",
  labels=levels)` to 1e-8 and agrees with the second implementation's
  reference. Ranks outside the declared levels, or no ranks at all, raise
  `InputError`.
