* **A keyless resume restores planning and selection, and budget skips no longer move a digest.**
  The blueprint and the choice now have a JSON form (`Kept.record`,
  `Kept.rebuild`), so a resume with no signing key rebuilds them from parsed
  JSON, never unpickling, instead of planning and selecting again. The
  blueprint keeps the extension-only capability keys planning registered and
  the digest of the registry it checked (`planning.fingerprint`, bound
  environment left out); restoring it registers those keys on the run's
  registry and refuses (`ConfigError`) a registry that differs from the one
  the plan was checked against. The choice's JSON form leaves out its
  refits (the final evaluation fits the selected pipeline again), and a
  choice with a pending charter confirmation still has none. A skip reason
  quoting seconds left ("needs about 0.2 s but 0.0 s remain") stays in the
  product and its reports, but a kept product's digest holds only its
  stable code, the wording with every figure masked (`products.settle`,
  `products.mask`): the reason of each skipped-work entry and the error of
  each skipped trial. Breaking: `planning.Blueprint` holds `extensions` and
  a `registry` digest instead of the registry itself (build it with
  `Blueprint.make`); `Choice.summary` no longer names its refits; a kept
  blueprint or choice written before this change, or a digest of a product
  that skipped budgeted work, no longer matches, so those stages run again
  on resume.
