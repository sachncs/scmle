* **Single-word names in `scmle.evaluation`, `scmle.models`, `scmle.inference` and `scmle.serving`, phase 6 close (lane close-models).**
  Breaking: `scripts/renames/close_lanemodels.toml` is applied. 50 names
  change, with no aliases: 2 classes (`conformal.ConformalCalibrator` is
  `Calibrator`, `serving.modality.ModalityHttpServing` is `Service`), 37
  functions and methods (`proper_scores.pinball_loss` is `pinball`,
  `ranking.mean_ndcg` is `ndcg`, `uplift.qini_coefficient` is `qini`,
  `effective_sample_size` is `kish` in three modules, ...) and 11
  attributes (`Segmenter.default_threshold` and its constructor keyword are
  `fallback`, `Cross.control_effect_` is `control_`, ...). The full list is
  in `docs/RENAMES.md` under "Name renames". Stored record keys are
  unchanged (`selection_optimism`, `qini_curve`, `r2_mean`, the TabPFN
  checkpoint's `train_features_`). `BUNDLE_FORMAT` goes from 8 to 9 because
  the uplift, threshold and network estimators pickled in a bundle rename
  fitted attributes; `Bundle.load` refuses a format 8 bundle with the
  existing message: retrain and save it again. The deep-learning
  checkpoint schema version goes from 1 to 2 for the same reason (the run
  token is `token_`, formerly `state_id_`), so an older checkpoint is
  refused. Pinned API: `modality.Service` and the `Bundle` signatures
  (`tests/fixtures/public_api.json` regenerated, migration note in
  `docs/API_STABILITY.md`).
