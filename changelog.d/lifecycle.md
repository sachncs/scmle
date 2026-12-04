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

* **The kinds path gains signed curation, a `text` kind, a signed modality package with prediction, explanation stability and raw-payload serving.**
  Breaking: the signed curation record and its sources moved from
  `modality_lifecycle` to `scmle.pipeline.kinds.dossier` (`Curation`,
  `Curator`, `Extension`, `hashlike`, `normalise`, `SCHEMA` for the former
  `CURATION_SCHEMA_VERSION`, `SHA256` for `SHA256_LENGTH`), and
  `api.curator.Curator` signs through it; the lifecycle's `Preparer` is now
  a `dossier.Curator`. `kinds.text.TEXT` registers the `text` modality (the
  lifecycle's `Plaintext`): the document kind without PDF, which a text
  source may not list. `kinds.package.seal` writes a run's bundle signed
  beside a signed record binding it to the preparer's modality, dataset
  digest and feature names, and `kinds.package.Model.load` checks every
  binding before the bundle is read, then predicts from raw samples through
  the preparer. `kinds.explanation.explain` measures the stability of a
  package's finite-difference local attributions for its modality. It
  decides informativeness per sample: any sample with an all-zero report
  (a constant model, or a tree or boosting model whose slopes are zero at
  the step) is counted as `uninformative` and the stability suite fails,
  so tree models no longer pass on name-ordered ties. With
  `independent=True` it fails unless every explained sample has a passing
  independent reference and is informative.
  `serving.modality.Service` now takes any `Scorer` (the kinds `Model`, or
  the lifecycle `Predictor`, which gained `modality` and `digest`). The
  lifecycle `Lifecycle`, its preparers, `non_tabular.Modeler` and
  `project.Modality.run` still run the bounded lifecycle, so
  `modality_lifecycle` is not deleted yet.
