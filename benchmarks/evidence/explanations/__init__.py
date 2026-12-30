"""C19: explanations that do not reflect the model are caught.

The evidence of docs/preregistration/c19.md. Ten studies run an
explanation probe on a planted arm and its clean twin over the same seeds
of the `explanations` stream, using the shared generator
`benchmarks.evidence.planted`:

* `defects`: the probe subclasses that plant the H8, H9 and H10 defects
  (`Cached`, `Zeroed`, `Starved`) and the `Broken` and `Interacting`
  families.
* `studies`: `Design` (the registered studies), `Outcome`, `Report` and
  `Evidence`, which runs them and hashes the harness.

    python -m benchmarks.evidence.explanations --smoke
    python -m benchmarks.evidence.explanations --write
    python -m benchmarks.evidence.explanations --write --validation

`--smoke` runs two seeds per arm on the development stream and prints the
report; it decides nothing. `--write` runs the registered 200 seeds per arm
and writes `benchmarks/evidence/explanations.json`; with `--validation` it
draws the validation stream, once, for the registered run only.
"""
