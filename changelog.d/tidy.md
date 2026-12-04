**Fault harnesses name no `_`, and integration tests write current spellings**

The fault harnesses under `benchmarks/evidence/faults` (`sealing`, `splits`, `policies`) name their unused values `ignored` instead of `_`, and a new test holds that folder to the private-name rule. The CLI, project-runner and characterization integration tests now write `search.leaders`, `strategies.leaders`, `models.exclude.families` and the project `budget` keyword instead of the former `top_models`, `exclude_families` and `time_budget`, so they no longer lean on the migration they do not test.
