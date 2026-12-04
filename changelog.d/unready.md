* **A job process imports the supervisor's `scmle`, and an unready demo service no longer waits on a descendant's stderr.**
  `scmle.runners.local.Process` started `python -m scmle.runners.entrypoint`
  in the job's directory with the inherited `PYTHONPATH`, so a job could
  import another `scmle` (an installed copy, a stale checkout) than the code
  supervising it; the new `local.anchor` puts this package's source first
  on the job's `PYTHONPATH`, as `rehearsal.demo.client.anchor` already did
  for demo services. `client.drain` (and so `client.unready`) read a stopped
  service's stderr to its end, which a surviving descendant holding the
  pipe could delay for as long as it lived; it now reads for at most
  `client.DRAIN_SECONDS` (1 s, five readiness polls) after the stop.
