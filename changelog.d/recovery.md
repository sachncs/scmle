* **A project job records its run again, and rehearsal services run the harness's own `scmle`.**
  `scmle.runners.project` read `result.run_id` after the run result was
  renamed to `results.Run.identifier`, so every project job failed after its
  run had finished ("'Run' object has no attribute 'run_id'"); it now reads
  `identifier` (the recorded `result.json` keeps its `run_id` key). The fault
  rehearsal started `serve.py` and its helper children from the service
  folder, so they imported whatever `scmle` the interpreter's path resolved
  (an installed checkout or an inherited `PYTHONPATH`) rather than the code
  driving them; from a second checkout the services never became ready. The
  new `scmle.rehearsal.demo.client.anchor` puts the running package's source
  first on the child's `PYTHONPATH`, used by `client.launch`,
  `harness.Fleet.start` and `harness.Fleet.child`.
