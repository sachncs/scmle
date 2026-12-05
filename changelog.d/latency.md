* **`scmle serve` scores concurrent requests in milliseconds and stops growing with each connection.**
  C7 measured a 1-record request at p95 0.662 s against 0.1 s, and a
  100-record one at 0.627 s against 0.5 s, with four clients. One request
  alone took about 0.009 s, so most of that time was not fixed overhead:
  it was concurrency. On the free-threaded interpreter the server ran its
  read-only model calls at the same time (SRV-1), and calls on one shared
  scikit-learn forest contend on the shared trees and on the global
  warnings lock that scikit-learn takes several times per tree. Four
  concurrent 1-record `predict_proba` calls took 0.30 s each, against
  0.004 s alone and 0.015 s when run one after another. `Server.infer` now
  runs read-only calls one at a time through
  `serving.server.turnstile.Turnstile`. A caller that waits
  `turnstile.WAIT_SECONDS` (3.5 s: seven queued calls at the 0.5 s
  100-record objective) assumes the holder hung, replaces the lock and
  goes on. A hung call therefore delays the calls behind it once and
  never turns them into 504s, and a model with series features still
  scores under its own lock. With four clients against the C7 forest,
  p95 fell to 0.036 s for 1 record and 0.053 s for 100 records.
  The replica also grew without bound: about 25 KiB per request, even
  for `/livez`. Every connection started a thread, and on the
  free-threaded interpreter what the signal monitor kept of a request
  pinned the dead thread's heap pages. `Listener` now answers each
  connection on an idle daemon thread when one is free and starts a new
  one otherwise, with no cap, so idle sockets that never send a request
  cannot keep `/livez` or `/predict` waiting behind them; a thread idle
  for `web.RETIRE` seconds (the 10 s request I/O timeout) ends. 4,000 `/livez` requests now add 12 MiB instead of
  504 MiB, and the 4-client load levels off near 470 MiB instead of
  climbing past 600 MiB. That is still above the 400 MiB objective.
