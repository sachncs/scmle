* **Planning, training, selection, final-evaluation and package products digest the same in two clean runs.**
  A run that hits its time budget still stores skip messages quoting the
  seconds left, so its digest still depends on host load. The kill -9
  evidence found the planning,
  final-evaluation and package product digests differing between clean
  runs. `products.untimed` now
  also leaves out the wall-clock stamps and host readings the phase-6
  renames moved off the `*_seconds` and `*_at` names (`products.READINGS`:
  `elapsed`, `generated`, `timestamp`, `latency`, `observed_peak_gb` and
  the other stamps). A kept product is digested by the JSON form of its
  fields (`Kept.summary`), so the blueprint no longer carries the
  free-disk reading of its pickled capability registry into its digest;
  only a product with a field that has no JSON form (a fitted model) is
  still digested by its pickled bytes. The package digests its evidence
  graph without the file digests of stamped documents
  (`packaging.STAMPED`) plus its evaluation record, stamps left out.
  Breaking: kept products written before this change carry no
  authenticated digest and run their stage again on resume. With no
  signing key, a kept product that defines a JSON form (`Kept.record`,
  `Kept.rebuild`) is written as that JSON, never pickled, and a keyless
  resume rebuilds it when it digests to the recorded value; a keyed
  resume still reads only signed envelopes, and an unsigned pickle is
  still never loaded. The training search has such a JSON form, and the
  selection is digested with its refits named by trial id, not by their
  pickled bytes. Breaking: `Trial.fit` is renamed `Trial.seconds` (stored
  trials migrate: `fit_seconds` and `fit` both read as `seconds`), so the
  measured duration ends in `products.TIMING` and is left out of digests;
  the leaderboard column is now `seconds`, and the SQL and MLflow stores
  keep their `fit_seconds` column and metric, filled from it.
