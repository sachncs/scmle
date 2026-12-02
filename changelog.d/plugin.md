* **Breaking: an enrolled plugin stage can no longer mint, bind or open the locked test set.**
  Stages enrolled under plugin kind `stages` used to run with the board's
  raw locked test set, so one could bind and open it before any selection,
  unrefused and unrecorded; only the final evaluation wrapped it in the
  custody journal. `defaults.sequence` now runs each enrolled stage
  `Confined`: while it executes, the split holds a `Seal` that reports the
  test rows' count, ids and whether they were released, and refuses `mint`,
  `bind` and `open` with a `LeakageError` after appending a `refused` entry
  to the run's custody journal. The locked set is restored untouched when
  the stage ends, so the final evaluation opens it as before. An enrolled
  stage keeps its class name, state, needs and dependents.
