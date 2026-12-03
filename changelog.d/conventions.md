* **Error handlers name where their error goes, custody drops its `TEMPORAL` alias, and the origin tests train the checkout under test.**
  Breaking: `scmle.assurance.custody.pipeline.TEMPORAL` is removed; use
  `scmle.data.splitting.splitters.splitter.TIMED`, which it only re-bound.
  The handlers in `scmle.data.events` (its command line and line sources),
  `scmle.serving.server.workers`, `scmle.trail.origin` and the
  `python -m scmle.trail` command line now say in a `# handled:` comment
  where the error goes: a returned or recorded problem, a rejection reason,
  the future that carries it, or an exit code. The usage ledger's mirrored
  copies and the rebuild's `requirements.txt` are written with LF on every
  platform. The real-run fixture of `test_trail_origin` now trains with the
  tested tree's scmle first on `PYTHONPATH`. Before this change, a clone run
  with another checkout's interpreter trained that checkout's code and
  recorded its commit and dirty tree. The fixture skips, saying why, when
  the tree is not a git checkout. Cloning a non-repository fails with git's
  exit code 128, which `test_checkout_of_an_unknown_commit_fails` used to
  report when it cloned the source tree. That test now builds its own
  two-commit repository. The rebuild test skips when the bundle records a
  tree that is not clean. Its collection-time check now counts untracked
  files, as the build does.
