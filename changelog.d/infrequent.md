* **ONNX export handles a one-hot encoder that groups infrequent levels.**
  The default categorical encoder groups levels under 0.5 % of the rows
  (and any level unseen at scoring) into one infrequent column. skl2onnx
  cannot convert that grouping, so `scmle export-onnx` refused every table
  with such a level, credit-approval (OpenML 29) among them, before either
  ONNX gate ran. The training encoder is unchanged. The export now
  replaces each grouping encoder in its copy of the pipeline with a plain
  one-hot encoder whose categories are the levels kept apart plus one
  sentinel (`onnx_export.SENTINEL`), keeping the output columns in order.
  `onnx_export.feed` maps every other level, infrequent or unseen, to that
  sentinel before the graph runs. A grouped column that another block
  reads unchanged, or that two encoders group differently, is refused by
  name. Encoders that drop a column or handle unseen levels another way
  are left alone and still refused by the converter.
  The divergence gate is still the proof. On held-out rows with a rare
  level, an unseen level and missing values, the graph agrees with the
  pipeline within the float32 bound for logistic regression, random
  forest and ridge. On credit-approval the checked export passes, and the
  `export.onnx.divergence` fault and override and the `export.onnx.rows`
  override now reach their gates.
