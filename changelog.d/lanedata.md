* **New rename map for the phase 6 close on `scmle/data` and `scmle/assurance` (not applied).**
  `scripts/renames/close_lanedata.toml` gives one-word names to 22 of the
  539 compound names that `structure.py` still counts in the two packages:
  2 classes, 8 functions and methods, and 12 attributes. For example,
  `screen.screen_table` becomes `vet`, `vault.SealedTestSet` becomes
  `Vault`, `DbApiConnector` becomes `Database`, and
  `StreamingObjectStoreConnector` becomes `Stream`. `rename.py --dry-run`
  accepts the map with no refusals. The other 517 names are listed in its
  `[review]` table, each with a reason. 216 are the `to_dict` and
  `from_dict` record layer, which waits for one repo-wide map. 104 are
  all-caps names that `structure.compound` miscounts or that `rename.py`
  cannot rename. 97 are stored record keys, 16 are `p_value`, and 84 are
  other named exceptions. Breaking once applied: the renamed public names
  have no aliases.
