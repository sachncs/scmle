* **Stages passed to `Orchestrator(stages=...)` run confined, like enrolled ones.**
  Before, only stages enrolled in the plugin registry ran `Confined`; a
  stage handed to the orchestrator directly saw the raw locked test set and
  could bind it before the final evaluation. `orchestrator.confine` now
  confines every stage that is not a stock stage of exactly its own class
  (`defaults.sequence`), so such a stage gets the `Seal`, which refuses
  `mint`, `bind` and `open` and records the refusal in the custody journal.
  Breaking: a subclass of a stock stage passed directly (for example a
  custom `Assessment`) is confined too and can no longer open the locked
  set; only the stock stages keep it.
