"""Seeded planted-defect problems and the arms that decide a detector.

The shared generator of the responsible-ML claims C16 to C20
(docs/preregistration/README.md; plan/research/ml_testing.md section 0).
Benchmarks never import `tests`, so the ideas of the builder's unit-test
generator (`tests/planted.py`, `tests/planted_regression.py`) are written
again here with an effect-size parameter and a clean twin per family.

Modules:

* `streams`: `Stream`, a named seed stream `<module>.<split>`; the
  development and validation streams of a module never share a seed.
* `problems`: `Draw`, one seed's base columns, and `Problem`, one fitted
  problem with its stated and realised effect and its `diagnostics.Input`.
* `models`: `Sharpened` (an overconfident classifier) and `Blend` (an
  explainer with a share of model-independent attribution).
* `families`: one `Family` per defect (biased, shifted, attackable,
  memorizing, poisoned, backdoor, shortcut, miscalibrated, unfaithful),
  registered by name, each with `twin()`.
* `arms`: `Arm`, `Study`, `Tally` and `Result`: one probe class over the
  seeds of an arm, decided by the `detect` floor or the `alarm` ceiling of
  `acceptance.toml` through `benchmarks.acceptance`.
"""
