"""C16: fairness defects are detected and mitigations do what they claim.

The evidence module of docs/preregistration/c16.md. It runs the AIF360
audits of `scmle.evaluation.fairness` on planted defects and their clean
twins (`benchmarks.evidence.planted`), the C19 exclusion on a sparse
group, and CM13 on AIF360 Reweighing and equalized-odds post-processing.

    python -m benchmarks.evidence.equity --smoke
    python -m benchmarks.evidence.equity --write
    python -m benchmarks.evidence.equity --write --validation

Modules:

* `plants`: the families the generator lacks (`withheld`, `crossed`,
  `lopsided`, `sparse`, `careless`), their model wrappers, the `Spoiler`
  mitigation and `Checked`, CM13 on a mitigation instance.
* `design`: `Settings` (the `C16_*` variables), the rows (`Detection`,
  `Adequacy`, `Guarded`, `Comparison`) and `Plan`, every registered row.
* `runner`: `Run`, which runs the rows on one stream and writes
  `benchmarks/evidence/equity.json`, failures first.

Smoke runs draw `equity.development` and decide nothing; only `--write
--validation` at the registered seeds is the registered run, scheduled for
Wave D.
"""

import logging

logger = logging.getLogger(__name__)
