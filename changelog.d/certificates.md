* **Every certificate store is read by the gate it justifies (C1).**
  Five stores in `scmle/certificates` had no reader in the package; each is
  now read and verified by its gate, and a missing, unreadable, stale or
  failed certificate refuses the action it would have licensed, with the
  reason recorded. `ingest_certificates.json` and `f4_certificates.json`
  (`f4-reconciliation`): `reconcile.crosscheck` reads both when no gate is
  given (`reconcile.authority`), so an unexplained gap blocks only while both
  are current. `framing_certificates.json`: a selective-labels screen that
  finds nothing is relied on only while its certificate is current
  (`baseline.authority`); otherwise the baseline claim is `not_issued`.
  `f11_certificates.json`: the decision threshold is `attested` only while
  gates A1 and A1c are current and passed (`threshold.fingerprint`), and its
  record gains `certificate` (status and reason). `loop_certificates.json`:
  `Preregistration.retrain` makes an L1 alarm retrain only while gates H1 and
  H2 are current, passed and measured under the loop's reference risk,
  tolerance and alarm level (`scmle.governance.loop.warrant`); otherwise the
  alarm escalates `l1_alarm_investigate` with the reason. The readers live
  in `scmle.certificates` (`examine` for gate stores, `review` for detector
  stores, `Warrant`). Gate stores are matched on a `method_hash` over package
  code; the f11 and loop stores carry only `code_hash`, which also covers
  harness code an installed package cannot hash, so until the harness writes
  `method_hash` and re-certifies, those gates read as stale. Every shipped
  store is stale on today's code, so today a reconciliation gap warns, the
  baseline claim is not issued, the threshold is `unverified` and an alarm
  does not retrain. Breaking: `decision.f11` gains `certificate`, and its
  `tier` is `unverified` without a current certificate. A gate store
  reads as a typed `scmle.certificates.Document`, and its `charter_inputs`
  keep only numeric settings. Tests of what a licensed gate does get
  current certificates from the `certified` fixture
  (`tests/support_certificates.py`). The
  `f4-asof-reconstruction` and `f4-leakage-skill` certificates still justify
  no live gate (the as-of check has no product caller; the screen,
  certified in `screen_certificates.json`, replaced the skill test) and are
  left for the harness to drop.
