* **ONNX export works again for pipelines with categorical features.**
  Since C9 every categorical encoder starts with `anonymity.Mask`, which the
  converter has no shape calculator for, so every export with a categorical
  column was refused. The rare-level tokens are keyed digests no ONNX
  operator computes, so `onnx_export.feed` now applies each fitted `Mask` to
  its input columns before the graph runs and the exported graph holds an
  identity in its place, as it already did for casts and text imputers;
  the divergence gate passes at the unchanged float32 tolerance, rare and
  unseen levels included. A `Mask` that is not the first step of a column
  block, covers unnamed columns, shares a column with an unmasked block, or
  maps a column differently from another `Mask` is refused by name.
  Breaking: `scmle.security.leaks.FLOOR` is removed; the scanner reads the
  one anonymity floor, `scmle.contracts.artifacts.FLOOR`, at use.
