* **The bounded modality lifecycle is deleted; the preparers, `project.Modality` and `non_tabular.Modeler` run on the kinds path.**
  Breaking: `scmle.pipeline.modality_lifecycle` is gone (plan item 1.J,
  final step). The seven in-memory preparers moved to
  `scmle.pipeline.kinds.preparers` (`audio.Audio`, `document.Document` and
  `document.Plaintext`, `geospatial.Geospatial`, `graph.Graph`,
  `image.Image`, `raster.Imagery`, `video.Footage`), with their decision
  scores in `kinds.preparers.scoring`; the `Preparer` base, `Batch` and
  `Partitions` are in `kinds.prepared`, and each bound moved beside its user
  under a single-word name (`graph.NODES`, `EDGES`, `FEATURES`;
  `audio.LEVELS`, `CEILING`; `image.CHANNELS`; `raster.MATRIX`,
  `CHANNELED`; `prepared.RANK`). `project.Modality.run(budget)` now trains
  the preparer's rows on the shared engine, seals a signed
  `kinds.package` under `model` and returns the verified
  `kinds.package.Model`; `Modality.train` refuses a preparer whose curation
  has an unresolved blocking finding (`kinds.prepared.screen`) and a
  manifest that does not describe the dataset, before the engine runs.
  `non_tabular.Modeler.run(budget)` is `Modality.run` behind the exact
  built-in allowlist, and its `Predictor` wraps the package (`model`), the
  `Scope`, and the observed preparer's drift; it is a `serving.modality`
  `Scorer`. The opt-in and argument checks moved to `kinds.prepared.consent`
  and `vet`, and refuse with `capabilities.UnsupportedError`;
  `non_tabular.UnsupportedError` is removed. Removed with the lifecycle:
  its signed report (`modality_lifecycle.json`), recovery checkpoints and
  resume, the performance budget and baseline, the per-stage evidence and
  declaration (`Modality.declaration`), the cancellation token (`cancel`
  remains), and the `Lifecycle`, `Predictor`, `Record`, `Checkpoint` and
  `Board` classes. scmle no longer reads a lifecycle report, checkpoint or
  package: retrain to serve such a model. `docs/RECORD_KEYS.md` drops
  their four record kinds. Audited serving (`Service(audited=True)`) needs
  a verified report digest that no kinds package carries yet, so it
  refuses every package until a run report is bound. The modality-specific
  explanations (`Preparer.elucidate`) are unchanged but no longer run
  automatically; `kinds.explanation.explain` measures a package's
  explanation stability. An extension preparer (`modalities.Bespoke`,
  formerly run by the lifecycle as `extension-only`) can no longer be
  trained or packaged: `Modality.train` and `run` refuse it with
  `capabilities.UnsupportedError` before curation, because no kind is
  registered for it and running it under another kind's records would
  overstate its support. `project.Curator` still curates and signs it.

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
