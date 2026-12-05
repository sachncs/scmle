* **The data, capabilities and operations pages and the tutorial name the current API, and their training snippets run.**
  The C12 snippet run found these pages still calling names the phase 6
  renames replaced (`Catalog.from_data`, `Stream.source_identity`,
  `Receipt.batch_id`, `Bucket(decoder_name=...)`, `video.Metadata(frame_count=...)`,
  `Coordinate(model_family=...)`, `Bundle.rotate_signing_key`,
  `Slo(metric_name=...)`, `server.HttpServing`, `Mapper(case_insensitive=...)`,
  `Bundle.export_onnx`), and the tutorial still wrote former configuration
  spellings (`max_model_mb`, `threshold_objective`, `exclude_families`).
  Each snippet now uses the current name. Three snippets that train a
  modality (`data.astro`, `capabilities.astro`, `operations.astro`) failed
  with "all trials failed": trials start in forkserver or spawn processes
  that re-import the main module, and a script without
  `if __name__ == "__main__":` re-runs itself in each one. They now keep
  their work under that guard, as the tutorial already asks. The tutorial
  says the `onnx` extra does not install on free-threaded Python 3.14
  (no onnxruntime wheel), so its ONNX export example cannot run there.
  `tests/docs/test_doc_pagedocs.py` checks the four pages' scmle names and
  keywords, the guard around training, and runs the snippets that need no
  trained model.
