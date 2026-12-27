"""ONNX export of a bundle's fitted pipeline, with a divergence gate.

The exported graph reproduces the pipeline's preprocessing and model for
inputs prepared the same way the framework prepares them: numeric columns as
float32 with unparseable and infinite values missing, categorical columns as
strings, rare levels as the tokens the pipeline's `anonymity.Mask` gives
them, and levels a one-hot encoder groups as infrequent as one sentinel
(see `replace`). Models or preprocessing steps the converter cannot express
are refused with a message naming them, never exported approximately. `verify`
is the gate: it blocks a graph whose predictions on held-out rows differ from
the native model beyond the float32 rounding bound.
"""

import copy
import hashlib
import importlib
import json
import math
import pathlib
from typing import Any

import numpy
import pandas
from sklearn import impute
from sklearn import pipeline
from sklearn import preprocessing

from scmle import durability
from scmle.contracts import errors
from scmle.data.validation import columns
from scmle.models.boosting import early_stopping
from scmle.models.sklearn import trees
from scmle.preparation import anonymity
from scmle.preparation import resampling
from scmle.preparation import weighting
from scmle.preparation import wrappers

OPSET = 17
ML_OPSET = 3
UNIT = float(numpy.finfo(numpy.float32).eps) / 2
"""Unit roundoff of float32, the arithmetic the graph runs in."""
OPERATIONS = 1024
"""Roundings along one prediction: a dot product or tree-ensemble sum over
at most this many terms, then one link function."""
DEFAULT_TOLERANCE = OPERATIONS * UNIT / (1 - OPERATIONS * UNIT)
"""gamma_n = n u / (1 - n u), the bound on the relative error of a float32
sum of n = OPERATIONS terms (Higham, Accuracy and Stability of Numerical
Algorithms, Lemma 3.1); about 6.1e-5, tighter than the former fixed 1e-4."""
RATE = 0.01
"""Share of diverging rows the gate rules out."""
CONFIDENCE = 0.95
"""Confidence with which the gate rules out `RATE`."""
ROWS = math.ceil(math.log(1 - CONFIDENCE) / math.log(1 - RATE))
"""Held-out rows needed: with none of `ROWS` rows diverging, a divergence
rate of `RATE` or more has probability (1 - RATE)**ROWS <= 1 - CONFIDENCE
(exact one-sided binomial bound); 299 rows for 1% at 95%."""
CASTS = (columns.Quantitative.floating, columns.Categorical.objectify)
"""Functions `feed` applies before the graph runs; any other function
transformer is refused, never replaced by an identity."""
SENTINEL = "\x00infrequent"
"""Level `feed` gives every value a grouping one-hot encoder treats as
infrequent; the rewritten encoder's last category per grouped column."""
INSTALL_HINT = "install the 'onnx' extra (skl2onnx, onnxruntime)"
WRAPPERS = (
    weighting.Reweighter,
    resampling.Resampled,
    resampling.Density,
)


def load() -> tuple[Any, Any]:
    """Imports the converter and runtime, or explains how to install them.

    Returns:
        The `skl2onnx` module and the `onnxruntime` module.

    Raises:
        ArtifactError: If either module cannot be imported.
    """
    try:
        convert = importlib.import_module("skl2onnx")
        runtime = importlib.import_module("onnxruntime")
    except ImportError as error:
        raise errors.ArtifactError(
            f"ONNX export: {INSTALL_HINT}; "
            "scmle.deploy.packaging.scaffold(bundle, directory) packages "
            "any model as a ready-to-run service without it"
        ) from error
    return convert, runtime


MODEL_WRAPPERS = (
    early_stopping.Holdout,
    wrappers.Encoded,
    wrappers.Flattener,
    wrappers.Forwarder,
    wrappers.Curried,
    wrappers.Monotone,
)
CODES_KEY = "label_codes"
MANIFEST = ".manifest.json"
"""Suffix of the export manifest written beside the graph."""


def enrol() -> None:
    """Registers LightGBM and XGBoost converters when onnxmltools exists.

    Nothing is registered when any of the needed modules cannot be imported.
    """
    try:
        registry = importlib.import_module("skl2onnx")
        shapes = importlib.import_module(
            "skl2onnx.shape_calculators.linear_classifier"
        )
        regression_shapes = importlib.import_module(
            "skl2onnx.shape_calculators.linear_regressor"
        )
        lightgbm = importlib.import_module("lightgbm")
        xgboost = importlib.import_module("xgboost")
        light = importlib.import_module(
            "onnxmltools.convert.lightgbm.operator_converters.LightGbm"
        )
        xgb = importlib.import_module(
            "onnxmltools.convert.xgboost.operator_converters.XGBoost"
        )
    except ImportError:
        # handled: optional onnxmltools stack absent; nothing registered,
        # documented
        return
    options = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
    classify = shapes.calculate_linear_classifier_output_shapes
    regress = regression_shapes.calculate_linear_regressor_output_shapes
    for estimator, shape, convert, choices in (
        (lightgbm.LGBMClassifier, classify, light.convert_lightgbm, options),
        (lightgbm.LGBMRegressor, regress, light.convert_lightgbm, None),
        (xgboost.XGBClassifier, classify, xgb.convert_xgboost, options),
        (xgboost.XGBRegressor, regress, xgb.convert_xgboost, None),
    ):
        package = "LightGbm" if convert is light.convert_lightgbm else "XGBoost"
        registry.update_registered_converter(
            estimator,
            package + estimator.__name__,
            shape,
            convert,
            options=choices,
        )


def unwrap(fitted: Any) -> pipeline.Pipeline:
    """Finds the fitted scikit-learn pipeline inside the framework's wrappers.

    Args:
        fitted: A fitted estimator, possibly wrapped.

    Returns:
        The pipeline underneath the wrappers.

    Raises:
        ArtifactError: If the model is not a plain pipeline underneath.
    """
    current = fitted
    while isinstance(current, WRAPPERS):
        current = current.estimator_
    if not isinstance(current, pipeline.Pipeline):
        raise errors.ArtifactError(
            f"ONNX export is not supported for {type(current).__name__}; "
            "scmle.deploy.packaging.scaffold(bundle, directory) packages "
            "any model as a ready-to-run service instead"
        )
    return current


def imputes(step: Any) -> bool:
    """Checks whether `step` fills missing text with a constant token.

    Args:
        step: A pipeline step.

    Returns:
        True for a constant-strategy simple imputer with a string fill value.
    """
    return (
        isinstance(step, impute.SimpleImputer)
        and step.strategy == "constant"
        and isinstance(step.fill_value, str)
    )


def passthrough() -> Any:
    """Returns an identity that stands in for steps done before the graph.

    Returns:
        A fitted identity function transformer.
    """
    return preprocessing.FunctionTransformer().fit(numpy.zeros((1, 1)))


def casts(step: Any) -> bool:
    """Checks whether `feed` already does what `step` does.

    Args:
        step: A pipeline step.

    Returns:
        True for a cast in `CASTS`, an identity function transformer, or a
        constant text imputer.

    Raises:
        ArtifactError: For a function transformer whose function the graph
            cannot express; replacing it by an identity would diverge.
    """
    if not isinstance(step, preprocessing.FunctionTransformer):
        return imputes(step)
    if step.func is None or step.func in CASTS:
        return True
    raise errors.ArtifactError(
        "ONNX export cannot express the function transformer "
        f"'{getattr(step.func, '__name__', step.func)}'; "
        "scmle.deploy.packaging.scaffold(bundle, directory) packages any "
        "model as a ready-to-run service instead"
    )


def uncast(model: Any) -> Any:
    """Copies a model, replacing its type casts and text imputers by identities.

    Casting columns to float (infinite values to missing) or to objects,
    filling missing text with the missing token, and replacing rare levels
    by their keyed tokens (`anonymity.Mask`, an HMAC no ONNX operator
    computes) happen before the graph runs (see `feed`), because the
    converter cannot express them. Only pipelines
    and column transformers (found through `transformers_`) are searched,
    nested to any depth.

    Args:
        model: A fitted pipeline.

    Returns:
        A deep copy in which every cast, constant text imputer and `Mask` is
        an identity; `model` is not modified.

    Raises:
        ArtifactError: For any other function transformer (see `casts`), or
            for masks or grouping `feed` cannot apply (see `masks`, `agree`
            and `grouping`).
    """
    agree(masks(model))
    grouping(model)
    clone = copy.deepcopy(model)
    grouping(clone, rewrite=True)
    stack: list[Any] = [clone]
    while stack:
        node = stack.pop()
        if isinstance(node, pipeline.Pipeline):
            for index, (name, step) in enumerate(node.steps):
                if isinstance(step, anonymity.Mask) or casts(step):
                    node.steps[index] = (name, passthrough())
                else:
                    stack.append(step)
        elif hasattr(node, "transformers_"):
            for index, (name, step, cols) in enumerate(node.transformers_):
                if isinstance(step, anonymity.Mask) or casts(step):
                    node.transformers_[index] = (name, passthrough(), cols)
                elif not isinstance(step, str):
                    stack.append(step)
    return clone


def grouper(step: Any) -> preprocessing.OneHotEncoder | None:
    """Finds the infrequent-grouping one-hot encoder a column block ends in.

    Args:
        step: A column transformer's block.

    Returns:
        The block's fitted encoder when it groups infrequent levels, takes
        unseen levels as infrequent, drops no column and every earlier step
        runs in `feed` (so `feed` sees the encoder's input), else None.
    """
    earlier: list[Any] = []
    if isinstance(step, pipeline.Pipeline):
        earlier = [s for ignored, s in step.steps[:-1]]
        step = step.steps[-1][1]
    groups = (
        isinstance(step, preprocessing.OneHotEncoder)
        and step.handle_unknown == "infrequent_if_exist"
        and step.drop is None
        and any(c is not None for c in step.infrequent_categories_)
    )
    if groups and all(
        isinstance(s, anonymity.Mask) or casts(s) for s in earlier
    ):
        return step
    return None


def grouping(model: Any, rewrite: bool = False) -> dict[str, set[str]]:
    """Finds each input column whose levels an encoder groups as infrequent.

    Args:
        model: A fitted pipeline.
        rewrite: Also replace each grouping encoder in `model` (see
            `replace`); only for a copy, as `uncast` makes.

    Returns:
        Each grouped input column mapped to the levels its encoder keeps
        apart; `feed` gives every other level `SENTINEL`.

    Raises:
        ArtifactError: When a grouped column is read elsewhere unchanged,
            two encoders keep different levels apart in it, or a kept level
            is `SENTINEL`.
    """
    kept: dict[str, set[str]] = {}
    plain: set[str] = set()
    stack: list[Any] = [model]
    while stack:
        node = stack.pop()
        if isinstance(node, pipeline.Pipeline):
            stack.extend(step for ignored, step in node.steps)
            continue
        for index, (ignored, step, cols) in enumerate(
            getattr(node, "transformers_", ())
        ):
            stack.extend([] if isinstance(step, str) else [step])
            encoder = grouper(step)
            if encoder is None:
                plain.update(c for c in list(cols) if isinstance(c, str))
                continue
            levels: list[list[Any]] = []
            for column, values, rare in zip(
                named(cols),
                encoder.categories_,
                encoder.infrequent_categories_,
                strict=True,
            ):
                apart = [v for v in values if v not in set(rare or ())]
                levels.append(apart if rare is None else [*apart, SENTINEL])
                keys = {str(v) for v in apart}
                if rare is None:
                    plain.add(column)
                elif kept.setdefault(column, keys) != keys or SENTINEL in keys:
                    raise errors.ArtifactError(
                        f"ONNX export cannot feed column '{column}': its "
                        "one-hot encoders group infrequent levels differently"
                    )
            if rewrite:
                replace(node, index, encoder, levels)
    shared = plain.intersection(kept)
    if shared:
        raise errors.ArtifactError(
            "ONNX export cannot feed both grouped and ungrouped levels to "
            f"columns {sorted(shared)}"
        )
    return kept


def replace(
    node: Any,
    index: int,
    encoder: preprocessing.OneHotEncoder,
    levels: list[list[Any]],
) -> None:
    """Replaces a grouping encoder by a plain one that knows `SENTINEL`.

    The converter cannot express infrequent grouping. The replacement has
    the same output columns: per column the levels kept apart, then
    `SENTINEL` for the infrequent one.

    Args:
        node: The column transformer holding the encoder's block.
        index: The block's index in `node.transformers_`.
        encoder: The fitted grouping encoder.
        levels: Per column, the replacement's categories.
    """
    name, step, cols = node.transformers_[index]
    rows = max(len(c) for c in levels)
    sample = numpy.column_stack(
        [numpy.resize(numpy.asarray(c, dtype=object), rows) for c in levels]
    )
    plain = preprocessing.OneHotEncoder(
        categories=levels,
        handle_unknown="ignore",
        sparse_output=encoder.sparse_output,
        dtype=encoder.dtype,
    ).fit(sample)
    if isinstance(step, pipeline.Pipeline):
        step.steps[-1] = (step.steps[-1][0], plain)
    else:
        node.transformers_[index] = (name, plain, cols)


def leading(step: Any) -> anonymity.Mask | None:
    """Finds the `Mask` a column block starts with.

    Args:
        step: A column transformer's block.

    Returns:
        The block when it is a `Mask`, the first step of a pipeline block
        when that is a `Mask`, else None.
    """
    if isinstance(step, pipeline.Pipeline):
        step = step.steps[0][1]
    return step if isinstance(step, anonymity.Mask) else None


def named(cols: Any) -> list[str]:
    """Reads a masked block's columns as names.

    Args:
        cols: The block's fitted column selection.

    Returns:
        The column names.

    Raises:
        ArtifactError: When the block selects columns other than by name.
    """
    names = list(cols)
    if not all(isinstance(c, str) for c in names):
        raise errors.ArtifactError(
            f"ONNX export needs the masked columns by name; got {names!r}"
        )
    return names


def masks(model: Any) -> list[tuple[anonymity.Mask, list[str]]]:
    """Finds every `Mask` and the input columns it covers.

    A `Mask` is expressible only as the first step of a column transformer's
    block (or as the block itself) over named columns: `feed` then applies
    it to those input columns before the graph runs. Pipelines and column
    transformers are searched, nested to any depth.

    Args:
        model: A fitted pipeline.

    Returns:
        Each fitted `Mask` with the column names of its block, in the order
        found.

    Raises:
        ArtifactError: For a `Mask` anywhere else, over unnamed columns, or
            over a column that another block reads unmasked; the graph would
            receive the wrong text there.
    """
    found: list[tuple[anonymity.Mask, list[str]]] = []
    plain: set[str] = set()
    stack: list[Any] = [model]
    while stack:
        node = stack.pop()
        if isinstance(node, anonymity.Mask):
            raise errors.ArtifactError(
                "ONNX export cannot place a categorical Mask that is not the "
                "first step of a column block"
            )
        if isinstance(node, pipeline.Pipeline):
            stack.extend(step for ignored, step in node.steps)
            continue
        for ignored, step, cols in getattr(node, "transformers_", ()):
            mask = leading(step)
            if isinstance(step, str):
                continue
            if mask is None:
                plain.update(c for c in list(cols) if isinstance(c, str))
                stack.append(step)
                continue
            found.append((mask, named(cols)))
            if isinstance(step, pipeline.Pipeline):
                stack.extend(s for ignored, s in step.steps[1:])
    shared = plain.intersection(c for ignored, names in found for c in names)
    if shared:
        raise errors.ArtifactError(
            "ONNX export cannot feed both masked and unmasked text to "
            f"columns {sorted(shared)}"
        )
    return found


def agree(found: list[tuple[anonymity.Mask, list[str]]]) -> None:
    """Blocks a column that two masks would map differently.

    The graph has one input per column, so every `Mask` over a column must
    give each of its levels the same text.

    Args:
        found: What `masks` returned.

    Raises:
        ArtifactError: Naming the column, when two masks over it differ in
            key, hidden levels or named levels.
    """
    seen: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {}
    for mask, names in found:
        for column, key in zip(names, mask.feature_names_in_, strict=True):
            mapping = (
                mask.salt,
                tuple(mask.hidden[str(key)]),
                tuple(mask.named[str(key)]),
            )
            if seen.setdefault(column, mapping) != mapping:
                raise errors.ArtifactError(
                    f"ONNX export cannot feed column '{column}': two "
                    "categorical masks map its levels differently"
                )


def export(bundle: Any, path: str | pathlib.Path) -> pathlib.Path:
    """Writes the bundle's pipeline as an ONNX file.

    Registers LightGBM and XGBoost converters in the converter's global
    registry when `onnxmltools` is available. Classifiers are exported
    without the ZipMap output. A model trained on integer class codes gets a
    `label_codes` entry in the file's metadata so that scoring maps the codes
    back to labels. The file is written atomically.

    Args:
        bundle: A fitted `Bundle`.
        path: Destination file.

    Returns:
        The path written.

    Raises:
        ArtifactError: For models that cannot be exported faithfully, when
            an inference-time calibrator is attached (the graph would not
            reproduce `predict_proba`), or when the extra is not installed.
    """
    converter = load()[0]
    types = importlib.import_module("skl2onnx.common.data_types")
    task = bundle.schema.task
    if task not in {
        "binary_classification",
        "multiclass_classification",
        "regression",
    }:
        raise errors.ArtifactError(
            f"ONNX export does not support {task} models"
        )
    if bundle.calibrator is not None:
        raise errors.ArtifactError(
            "ONNX export would not reproduce the attached probability "
            "calibrator; export before calibrating"
        )
    enrol()
    fitted = uncast(unwrap(bundle.pipeline))
    model_step = fitted.steps[-1][1]
    encoded = False
    while isinstance(model_step, MODEL_WRAPPERS):
        encoded = encoded or hasattr(model_step, "encoder_")
        model_step = model_step.estimator_
    # The converter looks estimators up by exact type.
    if isinstance(model_step, trees.Symmetric):
        model_step = model_step.plain()
    fitted.steps[-1] = (fitted.steps[-1][0], model_step)
    options = (
        {id(fitted.steps[-1][1]): {"zipmap": False}}
        if bundle.classes is not None
        else None
    )
    try:
        model = converter.convert_sklearn(
            fitted,
            initial_types=[
                *(
                    (c, types.FloatTensorType([None, 1]))
                    for c in bundle.schema.numeric
                ),
                *(
                    (c, types.StringTensorType([None, 1]))
                    for c in bundle.schema.categorical
                ),
            ],
            options=options,
            target_opset={"": OPSET, "ai.onnx.ml": ML_OPSET},
        )
    except Exception as error:  # The converter raises many types.
        raise errors.ArtifactError(
            f"ONNX export is not supported for model "
            f"'{bundle.info.model}': {error}. "
            "scmle.deploy.packaging.scaffold(bundle, directory) packages "
            "any model as a ready-to-run service instead"
        ) from error
    if encoded:
        entry = model.metadata_props.add()
        entry.key, entry.value = CODES_KEY, "1"
    destination = pathlib.Path(path)
    durability.disk.write(destination, model.SerializeToString())
    return destination


def decode(bundle: Any, session: Any, labels: numpy.ndarray) -> numpy.ndarray:
    """Maps integer class codes back to labels when the graph was trained so.

    Args:
        bundle: The bundle the graph came from; supplies the class labels.
        session: The ONNX runtime session of the graph.
        labels: The graph's label output.

    Returns:
        The class labels when the graph carries the code marker, else
        `labels` as an array.
    """
    meta = session.get_modelmeta().custom_metadata_map
    if meta.get(CODES_KEY) == "1":
        decoded: numpy.ndarray = numpy.asarray(bundle.classes, dtype=object)[
            numpy.asarray(labels).astype(int)
        ]
        return decoded
    return numpy.asarray(labels)


def feed(bundle: Any, frame: pandas.DataFrame) -> dict[str, numpy.ndarray]:
    """Builds the exported graph's inputs from a validated frame.

    Args:
        bundle: The bundle the graph came from.
        frame: Incoming rows.

    Returns:
        One column array of shape (rows, 1) per input, keyed by column name:
        float32 for numeric columns (values that are not numbers and
        infinite values become NaN, as `columns.Quantitative.floating` does
        in the pipeline) and strings for categorical ones, with rare levels
        replaced by their tokens (as the pipeline's `anonymity.Mask` does),
        missing categories by the missing token, and levels a one-hot
        encoder groups as infrequent, or has not seen, by `SENTINEL`.

    Raises:
        ArtifactError: When the pipeline's masks or infrequent grouping
            cannot be applied before the graph (see `masks`, `agree` and
            `grouping`).
    """
    prepared = bundle.prepare(frame).copy()
    found = masks(unwrap(bundle.pipeline))
    agree(found)
    for mask, names in found:
        covered = mask.transform(prepared[names])
        for column, key in zip(names, covered.columns, strict=True):
            prepared[column] = covered[key]
    schema = bundle.schema
    inputs = {
        c: columns.Quantitative.scrub(prepared[c])
        .to_numpy(numpy.float32)
        .reshape(-1, 1)
        for c in schema.numeric
    }
    inputs |= {
        c: prepared[c]
        .astype(object)
        .where(prepared[c].notna(), columns.MISSING_TOKEN)
        .astype(str)
        .to_numpy()
        .reshape(-1, 1)
        for c in schema.categorical
    }
    for column, apart in grouping(unwrap(bundle.pipeline)).items():
        values = inputs[column]
        inputs[column] = numpy.where(
            numpy.isin(values, list(apart)), values, SENTINEL
        )
    return inputs


def enough(frame: pandas.DataFrame | None) -> pandas.DataFrame:
    """Blocks a held-out set too small for the divergence gate.

    It runs before conversion too, so a bad held-out set is refused
    before the converter is imported or run.

    Args:
        frame: Held-out rows; None means none were given.

    Returns:
        The rows, at least `ROWS` of them.

    Raises:
        BlockedError: With no rows or fewer than `ROWS`.
    """
    rows = 0 if frame is None else len(frame)
    if frame is None or rows < ROWS:
        raise errors.BlockedError(
            f"the ONNX divergence gate needs at least {ROWS} rows held out "
            f"from training to rule out a {RATE:.0%} divergence rate at "
            f"{CONFIDENCE:.0%} confidence; got {rows}"
        )
    return frame


def verify(
    bundle: Any,
    path: str | pathlib.Path,
    frame: pandas.DataFrame | None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, float]:
    """Blocks a graph whose predictions diverge from the native model.

    The gate scores held-out rows with both the graph and the in-process
    pipeline. Classes may disagree only on rows whose native top-two
    probability margin is within twice `tolerance`, the most a difference of
    `tolerance` per class can move the decision.

    Args:
        bundle: The bundle the graph came from.
        path: The ONNX file.
        frame: Held-out rows to compare on, at least `ROWS` of them; None
            (no rows given) blocks.
        tolerance: Largest allowed difference; a larger value is the
            override.

    Returns:
        `rows`, `max_difference` (largest absolute probability difference,
        or for regression the largest absolute difference relative to the
        larger of the largest absolute value and 1) and `label_agreement`
        (share of identical predicted labels, 1.0 for regression).

    Raises:
        BlockedError: With no rows or fewer than `ROWS`, when the difference
            exceeds `tolerance` or is NaN, or when a label differs on a row
            whose margin exceeds twice `tolerance`.
    """
    held = enough(frame)
    rows = len(held)
    runtime = load()[1]
    session = runtime.InferenceSession(str(path))
    outputs = session.run(None, feed(bundle, held))
    prepared = bundle.prepare(held)
    agreement, disagreements = 1.0, 0
    if bundle.classes is not None:
        expected = numpy.asarray(bundle.pipeline.predict_proba(prepared))
        difference = float(
            numpy.abs(numpy.asarray(outputs[1]) - expected).max()
        )
        agrees = decode(bundle, session, outputs[0]).astype(str) == (
            numpy.asarray(bundle.pipeline.predict(prepared)).astype(str)
        )
        agreement = float(numpy.mean(agrees))
        ranked = numpy.sort(expected, axis=1)
        clear = ranked[:, -1] - ranked[:, -2] > 2 * tolerance
        disagreements = int(numpy.sum(clear & ~agrees))
    else:
        expected = numpy.asarray(bundle.pipeline.predict(prepared), dtype=float)
        scale = max(float(numpy.abs(expected).max()), 1.0)
        difference = float(
            numpy.abs(numpy.asarray(outputs[0]).ravel() - expected).max()
            / scale
        )
    if not difference <= tolerance:
        raise errors.BlockedError(
            f"the ONNX graph differs from the pipeline by {difference:.2e} "
            f"on {rows} held-out rows (tolerance {tolerance:.1e})"
        )
    if disagreements:
        raise errors.BlockedError(
            f"the ONNX graph's labels differ from the pipeline's on "
            f"{disagreements} of {rows} held-out rows whose margin exceeds "
            f"{2 * tolerance:.1e}"
        )
    return {
        "rows": float(rows),
        "max_difference": difference,
        "label_agreement": agreement,
    }


def record(
    bundle: Any,
    path: pathlib.Path,
    report: dict[str, float] | None,
    tolerance: float,
) -> pathlib.Path:
    """Writes the export manifest beside the graph.

    The manifest names the graph by digest and says whether the divergence
    gate passed on it or was skipped on request.

    Args:
        bundle: The bundle the graph came from.
        path: The ONNX file.
        report: What `verify` returned, or None when the check was skipped.
        tolerance: The tolerance the gate used.

    Returns:
        The manifest's path: the graph's path with `MANIFEST` appended.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {
        "graph_sha256": f"sha256:{digest}",
        "model_name": bundle.info.model,
        "verified": report is not None,
        "tolerance": tolerance,
        "rows": None if report is None else int(report["rows"]),
        "max_difference": None if report is None else report["max_difference"],
        "label_agreement": (
            None if report is None else report["label_agreement"]
        ),
    }
    manifest = path.with_name(path.name + MANIFEST)
    content = json.dumps(document, indent=2, sort_keys=True) + "\n"
    durability.disk.write(manifest, content.encode("utf-8"))
    return manifest
