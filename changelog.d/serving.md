* **The tests that spawn demo services can no longer hang the suite, and say why a service never answered.**
  In the full suite on 68dbe98a two spawned `serve.py` processes stayed
  alive and listening with `/readyz` at 503: the suite ran from a snapshot
  of the code while the child imported the editable install's different
  `scmle`, so the bundle did not load. A service whose load fails stays up
  and unready by design; `stages.serve` waited out the 120 s readiness
  timeout and `client.unready` then read the live process's stderr to an
  end that never came. A new test (`test_serving_unready.py`) reproduces
  this with a corrupted bundle. The demo tests now carry hang guards
  derived from the demo's own bounds (training budget, readiness timeout,
  halt waits) and print each service's stderr when they stop it, and the
  lifecycle test reads the serve command's stderr on a thread with a
  bounded wait. The grace test captures its warning with `caplog.at_level`,
  so a `logging.disable` leaked by an earlier test no longer empties it;
  the memory-growth probe uses the renamed `registry.inventory`, reports
  the probe's stderr when it fails, and allows twice its run's 600 s
  budget instead of a fixed 300 s. The startup and serving times behind
  these bounds were measured on a machine shared with other agents (load
  average 64 to 83 on 12 cores), not idle, and each is scaled once to the
  worst load average seen (150).
