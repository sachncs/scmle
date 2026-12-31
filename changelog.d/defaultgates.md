* **Breaking: the default release gates decide release whenever success criteria are declared.**
  Beside `problem.criteria`, the release now rules the gate set of the
  holistic assessment (coverage, performance, baseline, leakage,
  calibration, intervals, corruption, fairness, privacy, identifiers,
  differential privacy, explanations and the card), configured from
  `assurance.gates` and the `fairness` bars, with the opt-outs of
  `assurance.optout`. Each gate failure is a release finding of kind `gate`
  naming the gate, its variables with their values and the observed
  interval; an unassessable fairness gate warns, refusing the fairness
  claim but not the release; an opted-out gate is recorded with its reason
  and measured outcome and never blocks. The rulings, opt-outs and claims
  are written under `assurance` in `release_evaluation.json`, and a run
  with criteria but no holistic assessment is blocked. A release fairness
  gate declared in an evaluation policy is now refused, and
  `Verdict.assess` no longer takes fairness reports. See docs/RENAMES.md.
