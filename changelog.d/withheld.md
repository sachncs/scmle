* **A failing diagnostic no longer writes its exception message to the run.**
  Breaking: `scmle.pipeline.suite.run` recorded a failed diagnostic's
  message and full traceback in `diagnostics/<name>.json`. Library errors
  quote the cell values they failed on, so any failing diagnostic could
  copy raw data into the run folder (C9). The report now keeps the
  exception type, the diagnostic name, the innermost
  `suite.FRAMES` (40) stack frames as file, line and function only, and
  the types of its causes; `error` reads `"<Type>: <suite.WITHHELD>"` and
  `failure.withheld` is True. No error type marks its message as free of
  data (`ScmleError` messages quote columns and values too), so every
  message is withheld. The log policy admits no raw data, so the message
  is not logged either; rerunning the diagnostic reproduces it. The
  `failure` record loses its `message` and `trace` keys. A test plants a
  value in a failing diagnostic's message and finds it in no file a run
  writes, under cooperative and hard enforcement.
