* **Null-skill runs draw the development stream before stage D.**
  `benchmarks/evidence/nulls.py` seeded its null tasks from the registered
  validation stream `coverage.null.validation`, which the pre-registration
  forbids drawing before stage D. Every run now seeds from
  `coverage.null.development` and decides nothing; the validation stream is
  left to the stage D entry point. `docs/preregistration/c3.md` records
  this as a dated clarification (2026-12-04) without changing the
  registration. No null result had been stored on the validation stream.
