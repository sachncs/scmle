* **C14 admits in-envelope wide tables: a fitted preparation estimate and a reserve whose elastic parts shrink first.**
  `profiler.rest` is refitted on the 30 development-split real tables of
  C14 with a per-column term (`REST_COLUMN`, `describe`'s tree per column,
  which the old model missed: arcene's 31 s was priced at 3.8 s), and its
  margin `REST_MARGIN` is now the one-sided 95 % upper prediction bound of
  the measured-to-fitted ratio (`REST_ALPHA`), 1.52. It is fitted to wall
  seconds, the quantity the budget gates, four runs at a time as C14 runs
  them, at load average 21-25. On the wide validation tables, never fitted
  on, it falls short for gina, fabert, isolet and Internet-Advertisements
  (5-41 %), and the tests record this. The reserve is split
  into a `floor` (refit, the least bootstrap, the other diagnostics,
  packaging) and elastic parts (explanations, the bootstrap above its least
  draws) that stop at their deadline; `Reserve.provision` shrinks the
  elastic parts to what the estimated preparation leaves (`shrink`,
  `Reserve.settle`), and admission needs only the floor. gina and fabert
  are now admitted at 30 s and return a model in 26.0-29.1 s in six
  end-to-end C14 runs; Bioresponse and Internet-Advertisements are
  still refused, and an infeasible budget is still refused with the
  smallest budget that fits. Breaking: the refusal message names the floor,
  not the full reserve. The profile withholds `top` levels shared by fewer
  than `leaks.FLOOR` rows from `dataset_profile.json` and records how many
  as `withheld`. `benchmarks/evidence/refusal.py` no longer runs the sealed
  acceptance split before stage D (`withhold`, `--acceptance`), and the C7
  budget docs give the table counts the code returns (35 + 31 = 66). The
  stored `refusal.json` and `budget.json` are stale until rewritten.
