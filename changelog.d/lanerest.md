* **Phase 6 close: rename map for the remaining packages (not applied).**
  `scripts/renames/close_lanerest.toml` covers every compound function,
  class and attribute name `scripts/structure.py` still counts outside the
  data, assurance, evaluation, models, inference, serving, pipeline,
  runtime, workflow, operations and monitoring packages. It gives a single
  word to the ones rename.py can change safely. Examples:
  `provenance.file_digest` becomes `fingerprint`,
  `contracts.metrics.PositiveLabelMetric` becomes `Binary`, the `Blueprint`
  column fields (`group_column` to `group`) follow the Project keywords, and
  the CLI `run_<action>` handlers take the action's name. Its `[review]`
  table lists each kept name first, with candidates and the reason it stays:
  stored record keys written through `dataclasses.asdict` or `KEYS`,
  certificate `TypedDict` keys, scikit-learn and pydantic hooks, the
  `to_dict`/`from_dict` protocol, all-caps constants, and pickled class
  families that need a module split. Breaking: once applied, the renamed
  names, including the public `cli.ProjectCommand`, `base.Ticket.job_id`
  and `base.Budget.max_cost`, have no aliases.
