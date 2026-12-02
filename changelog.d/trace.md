* **The bundle manifest records whether its source tree was clean.**
  `Manifest` gains a `tree` field, `clean`, `dirty` or `unknown`, probed by
  the new `environment.state` (`git status --porcelain`, untracked files
  counting as changes) when the bundle is built. Without git, outside a
  checkout, or when git fails or times out the state is recorded `unknown`,
  never guessed, and a manifest written before the field existed reads as
  `unknown`. The new `provenance.obstacles` lists why a bundle cannot be
  claimed rebuildable from its commit: an unknown commit, a dirty tree, or an
  unknown tree.
