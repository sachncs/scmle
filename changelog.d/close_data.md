* **Single-word names in `scmle.data` and `scmle.assurance`, phase 6 close (lane close-data).**
  Breaking: `scripts/renames/close_lanedata.toml` is applied. 22 names change,
  with no aliases: 3 classes (`DbApiConnector` is `Database`,
  `StreamingObjectStoreConnector` is `Stream`, `custody.vault.SealedTestSet`
  is `Vault`), 9 functions and methods (`screen.screen_table` is `vet`,
  `shift.permutation_p_value` is `rank`, `Charter.format_version` is
  `edition`, ...) and 10 attributes (`Contract.key_columns` is `keys`,
  `Confirmation.alpha_confirm` is `alpha`, ...). The full list is in
  `docs/RENAMES.md` under "Name renames". Stored record keys are unchanged:
  the charter budget still writes `alpha_confirm`. `BUNDLE_FORMAT` goes from
  7 to 8 because the text `Embedder` pickled in a bundle renames its fitted
  `encoded_last_` to `encoded_`. `Bundle.load` refuses a format 7 bundle
  with the existing message: retrain and save it again. Pinned API: the
  field `scmle.data.store.snapshot.Contract.key_columns` is `keys`
  (`tests/fixtures/public_api.json` regenerated, migration note in
  `docs/API_STABILITY.md`).
