* **Label noise leaves out unlabelled rows, and `Diagnostic.tasks` no longer breaks its module on Python 3.11 to 3.13.**
  The label-noise detector sorted the class labels with `numpy.unique`. A
  string target with missing labels mixed floats (NaN) with strings, and
  every run on such a table failed with "'<' not supported between
  instances of 'float' and 'str'" before it reached its gate. C1 recorded
  four real-data faults failing this way (admissibility.quarantine_all,
  confirm.single_use, vault.bind, vault.open). `labels.detect` now checks
  only the labelled rows (`labels.sample`): a row with no label has no
  class to be wrong about, and any audit of it is dropped. The cap draws
  from the labelled rows, with the same draw as before when none is
  missing. `checked` counts the labelled rows checked and `received` every
  row given.
  `Diagnostic.tasks` was annotated `frozenset[tasks.Task]` with a default.
  Python 3.11 to 3.13 evaluate that annotation after binding the field, so
  `tasks` named the default frozenset and `scmle.evaluation.diagnostics`
  failed to import. Every ONNX fault path, which runs under 3.13, failed
  with "'frozenset' object has no attribute 'Task'". The annotation now
  names `scmle.contracts.tasks.Task` by its full path, and the shadowing
  guard in `tests/unit/test_merge_annotations.py` holds with no exception.
