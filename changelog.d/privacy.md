* **Adversarial validation no longer quotes the user's data when a free-text input reaches it.**
  The adversary encoded numeric and categorical columns but passed
  graph-only inputs (free text) through raw, so its classifier failed on
  the first string and the recorded failure,
  `run/diagnostics/adversarial_validation.json`, quoted that cell
  verbatim: in the supply evidence, a name, a note and the access token
  planted in it. `shift.Adversary.encode` now codes every column that is
  neither numeric nor a date like a category, so the classifier reads only
  numbers and the report holds column names and statistics. The supply
  harness also declares each corpus run's task, so its three-level
  multiclass table is run and scanned rather than refused as ambiguous;
  the product's refusal to guess is unchanged.
