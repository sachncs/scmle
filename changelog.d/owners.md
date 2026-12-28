* **Breaking: the Wave B super-round 5 refactor moved the decision, custody, admissibility, leakage screen, robustness, ingest, causal, monitoring, claims audit and deployment ledger functions onto their classes, with no aliases.**
  Module-level functions are now methods of the classes that own their
  data, and kind ladders are registered subclasses. The leakage screen
  package no longer re-exports its names: import them from the defining
  module (`screen.vetting.Vetting`, `screen.scanner.Scanner`,
  `screen.outcome.Problem` and so on). `asof.Audit`, `plan.opener`,
  `labels.circularity`, `slo.parse`, `deployment_ledger.spending` and the
  custody v1 split-manifest reader are deleted, so a v1 manifest and an
  alert journal still keyed by `alert_id` are refused rather than migrated.
  `sequential_tests.GREATER`, `LESS` and `DIRECTIONS` are now
  `anytime.GREATER`, `anytime.LESS` and `anytime.Direction`; the `e_value`
  of `Betting`, `Mixture` and `Comparison` is `evidence`; `monitor.FeatureDrift`
  is `monitor.Shift`; `journal.Custodian` is `custodian.Custodian`. A first
  journal append now writes a count-0 reservation counter before its line.
  `claims_audit.verify(run_dir, key)` is `Audit(run_dir, key=key).verify()`.
  `docs/RENAMES.md` lists every name the refactor moved.
