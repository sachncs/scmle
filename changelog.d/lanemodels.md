* **Phase 6 close: rename map for the evaluation, models, inference and serving packages (not applied).**
  `scripts/renames/close_lanemodels.toml` covers every compound function,
  class and attribute name `scripts/structure.py` still counts in these four
  packages. It gives a single word to the 50 that rename.py can change
  safely: for example, the forecast mean absolute error becomes `mae`, the
  conformal calibrator class becomes `Calibrator` and the modality HTTP
  serving class becomes `Service`. A `rename.py --dry-run` of the map
  resolves every entry with no refusals. Its `[review]` table lists the
  other 256 names, each with its old name first, candidates and the reason it
  stays. The reasons include stored record keys, scikit-learn constructor
  parameters, `http.server` and `socketserver` hooks, the repository-wide
  record protocol, all-caps constants, names that need a module split, and
  pickled class families. Breaking: once applied, the renamed names,
  including the public modality serving class, have no aliases.
