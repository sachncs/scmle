* **`project.Modality` needs the experimental opt-in, and `Modality.train` runs an in-memory preparer on the shared engine.**
  Breaking: `scmle.api.project.Modality` now refuses to build without
  `experimental_opt_in=True`, as `non_tabular.Modeler` already did
  (`non_tabular.UnsupportedError`, the modality in its details).
  `non_tabular.consent` takes the modality's name instead of a `Scope`,
  and `non_tabular.vet` also checks the cancellation signal both surfaces
  took. The new `Modality.train(budget)` is the first of the seven parity
  items of plan 1.J on the kinds path: `kinds.prepared.tabulate` makes
  each of the preparer's samples one row (its features, its label in
  `label`, its cohort in `cohort`, the run's group), and the run is
  declared under the kind of the preparer's modality, its candidates
  listed as experimental (`kinds.prepared.admit`). A modality with no
  registered kind (`text`, or a caller's extension) is refused by name
  (`kinds.prepared.resolve`). The lifecycle itself, its signed curation,
  explanation stability, signed package and raw-payload serving are not
  yet on the kinds path, so `modality_lifecycle` is not deleted.
