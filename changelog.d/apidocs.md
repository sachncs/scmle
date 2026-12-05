* **The Python API page's examples run against the current API again.**
  The snippet evidence found sixteen failing examples on
  `docs/api`. Fourteen still used names that the phase 6 renames removed.
  They now use the current names: `Lakehouse.read`, `Curation.traceability`,
  `Sample.digest`, `Reader(reader=...)`, `Layout(version=...)`, image
  `Sample.load`/`Sample.parse`/`tags`/`metadata`, `Config(size=...)`,
  `Augmentation(source=...)`, `Curation.release`, audio and video
  `Sample.decode`, audio `Dataset.prepare`, `Features.names`/
  `materialize()`/`truncated`/`frames`, and geospatial `Dataset.parse`/
  `prepare`/`join` with `Placemark(identifier=...)`. The prose names
  `Dataset.group()` and `Sample.parse()`/`Sample.decode`. The other two,
  the `Modality` and `Modeler` examples, trained at module level. Trials
  run in spawned processes, so each trial re-ran the example on import and
  died while bootstrapping, and the run reported "all trials failed". These
  examples now train under `if __name__ == "__main__":`, like the
  lifecycle example. `tests/docs/test_doc_apidocs.py` runs every
  non-training example in a fresh process and checks that every training
  example has the guard.
