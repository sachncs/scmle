"""The files of a bundle directory and its format."""

import logging

logger = logging.getLogger(__name__)

# Format 2 signs and checksums the schema alongside every serialized model
# component. Format 1 bundles did not authenticate schema.json and are refused
# by the loader rather than silently weakening the trust boundary. Formats 3
# to 10 changed the module paths or class names stored in the pickled members:
# 3 for the class renames, 4 for the package layering (register phase 3,
# DES-13), 5 for the single-word names of lane data_assurance (phase 6:
# `SkewedLogTransformer` is `Logarithm`, `AsinhTarget` is `Asinh`), 6 for
# those of lane models (phase 6: the estimator, interval and calibrator
# classes such as `CvPlusEnsemble`, `QuantileIntervals`, `StoredShiftWeights`
# and `DirichletCalibrator`, and their attributes), 7 for those of lane rest
# (phase 6: the preparation wrappers, resamplers and selector such as
# `FlatPredictionClassifier`, `RandomOverSampler` and `SparseSelector`, and
# their attributes), 8 for those of lane close-data (phase 6: the text
# `Embedder`'s fitted `encoded_last_` is `encoded_`), 9 for those of lane
# close-models (phase 6: the fitted attributes of the uplift `Cross`, the
# network estimators and regressor heads, and `Segmenter.fallback`), 10 for
# those of lane close-rest (phase 6: `ResamplingClassifier` is `Resampled`,
# `PreprocessedResamplingClassifier` is `Preprocessed`, `IterativeImputation`
# is `Iterative`, `PlainSmote` is `Classic`, and the `Blueprint` fields).
BUNDLE_FORMAT = 10
MODEL_FILE = "pipeline.joblib"
SCHEMA_FILE = "schema.json"
REFERENCE_FILE = "reference.json"
CALIBRATOR_FILE = "calibrator.joblib"
CONFORMAL_FILE = "conformal.json"
QUANTILE_FILE = "quantile.joblib"
CV_PLUS_FILE = "cv_plus.joblib"
SHIFT_WEIGHTS_FILE = "shift_weights.joblib"
COVERAGE_FILE = "coverage_report.json"
NOVELTY_FILE = "novelty.joblib"
HISTORY_FILE = "series_history.parquet"
MANIFEST_FILE = "model_manifest.json"
