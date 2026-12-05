* **A training script without the `if __name__ == "__main__":` guard is refused with the guard named, not with "all trials failed".**
  Trials start with `forkserver` (or `spawn` on Windows), which re-import
  the main script in every child. A script that started training at
  module level started it again in each child, which died while
  bootstrapping; the run then reported only "all trials failed", every
  trial reading "trial process died (exit code 1)", and the cause was on
  the child's stderr alone. `limits.prepare` now calls `limits.guard`,
  which raises `errors.InputError` naming the guard idiom before any
  process starts. It refuses only when the call comes from the main
  script's own module-level code, on a line outside every `if` whose
  test reads `__name__` (read from the script's syntax tree, so `!=` with
  `else`, `in`, and compound tests such as `and` all count), so
  guarded scripts, packages run with `python -m`, `-c`, notebooks,
  interactive input and test runners are never refused. A script whose
  source cannot be read is not refused. Breaking: an unguarded script
  that reached the trials now stops with `InputError` before any
  trial instead of failing with "all trials failed".
