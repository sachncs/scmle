"""C17 evidence: models that break under attack or corruption are caught.

The registered analysis is docs/preregistration/c17.md, written before
this package. Twelve studies run the R1 evasion, poisoning, extraction and
corruption probes on planted defects of a stated size and on clean twins
from the same seeds, decided by the shared `detect` floor and `alarm`
ceiling of `acceptance.toml` (plan/research/ml_testing.md section 0).

    python -m benchmarks.evidence.attacks --smoke
    python -m benchmarks.evidence.attacks --write
    python -m benchmarks.evidence.attacks --write --validation

`--smoke` runs two seeds per arm on the development stream and prints the
report; it decides nothing. `--write` runs `seeds` (200) per arm and
writes `benchmarks/evidence/attacks.json`; with `--validation` it draws
the validation stream, once, for the registered run (Wave D).

Modules:

* `defects`: the `Amplifying`, `Susceptible` and `Extractable` families
  and the `Scrambled` served model.
* `studies`: the `Design` subclasses (`Paired`, `Clean`, `Operating`),
  their `Row`s, the `Report` and `Evidence`, the runner.
"""
