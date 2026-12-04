* **The reuse-journal fault's control run no longer inherits the fault run's spent confirmation set.**
  `sealing.replanted` signs the same charter over the same sampled bank
  calls for the fault and for its control. When `SCMLE_CONFIRMATIONS` was
  set, as the test suite's conftest does, both runs wrote to one register
  of spent confirmation sets. The fault run opened `C` before the planted
  journal was refused, so the control was then blocked at
  `confirm.single_use`. That block is correct product behaviour, not a
  false block. Each `replanted` run now keeps its own register in its lab
  folder. The run also gets a budget its preparation fits in
  (`sealing.JOURNALED`, 3600 s; `common.launch` now takes a per-run
  `budget`): on a loaded machine its 26214 rows took 240.5 s to prepare,
  and under the 180 s budget of the 400-row fault runs the control blocked
  at `train.first_trial`. The fault case is unchanged and still blocks at
  `confirm.reuse_journal` at run level.
