* **Tooling no longer points at the deleted modality lifecycle package.**
  `scripts/keys.py` files the vocabulary's two lifecycle `Curation` kinds
  under `pipeline/kinds/dossier.py`, where the record is now written and
  both old layouts are read (a new `MOVED` map), so a rebuild of
  `docs/record_keys.json` merges them into one kind. The reviewed
  justification keep for `engine.Board` as a lone interface is dropped
  (`Board` is now the concrete run state), and the `Regulator` keep names
  `Board.regulator` instead of the lifecycle board. The mutation evidence
  check now says a measured module that was deleted "no longer exists"
  instead of "changed since run".
