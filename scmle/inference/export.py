"""ONNX export of a bundle's fitted pipeline, with a divergence gate.

The exported graph reproduces the pipeline's preprocessing and model for
inputs prepared the same way the framework prepares them (see
`scmle.inference.lowering`). Models or preprocessing steps the converter
cannot express are refused with a message naming them, never exported
approximately. `Gate.verify` is the gate: it blocks a graph whose
predictions on held-out rows differ from the native model beyond the float32
rounding bound.
"""

import dataclasses
import hashlib
import importlib
import json
import logging
import math
import pathlib
from typing import Any
from typing import Self

import numpy
import pandas

from scmle import durability
from scmle.contracts import errors
from scmle.data.validation import columns
from scmle.inference import lowering
from scmle.models.boosting import early_stopping
from scmle.models.sklearn import trees
from scmle.preparation import wrappers

logger = logging.getLogger(__name__)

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
Algorithms, Lemma 3.1); about 6.1e-5."""
RATE = 0.01
"""Share of diverging rows the gate rules out."""
CONFIDENCE = 0.95
"""Confidence with which the gate rules out `RATE`."""
ROWS = math.ceil(math.log(1 - CONFIDENCE) / math.log(1 - RATE))
"""Held-out rows needed: with none of `ROWS` rows diverging, a divergence
rate of `RATE` or more has probability (1 - RATE)**ROWS <= 1 - CONFIDENCE
(exact one-sided binomial bound); 299 rows for 1% at 95%."""
HINT = "install the 'onnx' extra (skl2onnx, onnxruntime)"
WRAPPERS = (
    early_stopping.Holdout,
    wrappers.Encoded,
    wrappers.Flattener,
    wrappers.Forwarder,
    wrappers.Curried,
    wrappers.Monotone,
)
"""Model wrappers the exporter strips down to the plain estimator."""
TASKS = frozenset(
    {"binary_classification", "multiclass_classification", "regression"}
)
"""Tasks whose models the converter can express."""
MARKER = "label_codes"
"""Metadata key marking a graph whose model was trained on class codes."""
MANIFEST = ".manifest.json"
"""Suffix of the export manifest written beside the graph."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Runtime:
    """The converter and runtime modules of the `onnx` extra.

    Attributes:
        convert: The `skl2onnx` module.
        runtime: The `onnxruntime` module.
    """

    convert: Any
    runtime: Any

    @classmethod
    def load(cls) -> Self:
        """Imports the converter and runtime, or explains how to install them.

        Returns:
            The two modules.

        Raises:
            ArtifactError: If either module cannot be imported.
        """
        try:
            convert = importlib.import_module("skl2onnx")
            runtime = importlib.import_module("onnxruntime")
        except ImportError as error:
            logger.debug("refusing an ONNX export: the extra is missing")
            raise errors.ArtifactError(
                f"ONNX export: {HINT}; "
                "scmle.deploy.packaging.scaffold(bundle, directory) packages "
                "any model as a ready-to-run service without it"
            ) from error
        return cls(convert=convert, runtime=runtime)

    @staticmethod
    def enrol() -> None:
        """Registers LightGBM and XGBoost converters when onnxmltools exists.

        Nothing is registered when any of the needed modules cannot be
        imported.
        """
        try:
            registry = importlib.import_module("skl2onnx")
            shapes = importlib.import_module(
                "skl2onnx.shape_calculators.linear_classifier"
            )
            regressions = importlib.import_module(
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
            logger.debug("no boosting converters: onnxmltools is absent")
            return
        options = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
        classify = shapes.calculate_linear_classifier_output_shapes
        regress = regressions.calculate_linear_regressor_output_shapes
        for estimator, shape, convert, choices in (
            (
                lightgbm.LGBMClassifier,
                classify,
                light.convert_lightgbm,
                options,
            ),
            (lightgbm.LGBMRegressor, regress, light.convert_lightgbm, None),
            (xgboost.XGBClassifier, classify, xgb.convert_xgboost, options),
            (xgboost.XGBRegressor, regress, xgb.convert_xgboost, None),
        ):
            package = (
                "LightGbm" if convert is light.convert_lightgbm else "XGBoost"
            )
            registry.update_registered_converter(
                estimator,
                package + estimator.__name__,
                shape,
                convert,
                options=choices,
            )


class Exporter:
    """Exports one bundle's pipeline to ONNX and checks the graph against it.

    Attributes:
        bundle: A fitted `Bundle`.
    """

    def __init__(self, bundle: Any) -> None:
        """Binds the bundle.

        Args:
            bundle: A fitted `Bundle`.
        """
        self.bundle = bundle

    def flatten(self) -> tuple[Any, bool]:
        """Lowers the pipeline to the estimators the converter knows.

        Returns:
            The lowered copy of the pipeline (see `lowering.Graph.uncast`),
            its model unwrapped to the plain estimator, and whether a wrapper
            trained it on integer class codes.

        Raises:
            ArtifactError: For a pipeline the graph cannot express.
        """
        fitted = lowering.Graph.unwrap(self.bundle.pipeline).uncast()
        estimator = fitted.steps[-1][1]
        encoded = False
        while isinstance(estimator, WRAPPERS):
            encoded = encoded or hasattr(estimator, "encoder_")
            estimator = estimator.estimator_
        # The converter looks estimators up by exact type.
        if isinstance(estimator, trees.Symmetric):
            estimator = estimator.plain()
        fitted.steps[-1] = (fitted.steps[-1][0], estimator)
        return fitted, encoded

    def export(self, path: str | pathlib.Path) -> pathlib.Path:
        """Writes the bundle's pipeline as an ONNX file.

        Registers LightGBM and XGBoost converters in the converter's global
        registry when `onnxmltools` is available. Classifiers are exported
        without the ZipMap output. A model trained on integer class codes
        gets a `label_codes` entry in the file's metadata so that scoring
        maps the codes back to labels. The file is written atomically.

        Args:
            path: Destination file.

        Returns:
            The path written.

        Raises:
            ArtifactError: For models that cannot be exported faithfully,
                when an inference-time calibrator is attached (the graph
                would not reproduce `predict_proba`), or when the extra is
                not installed.
        """
        converter = Runtime.load().convert
        types = importlib.import_module("skl2onnx.common.data_types")
        bundle = self.bundle
        task = bundle.schema.task
        if task not in TASKS:
            logger.debug("refusing an ONNX export of a %s model", task)
            raise errors.ArtifactError(
                f"ONNX export does not support {task} models"
            )
        if bundle.calibrator is not None:
            logger.debug("refusing an ONNX export of a calibrated model")
            raise errors.ArtifactError(
                "ONNX export would not reproduce the attached probability "
                "calibrator; export before calibrating"
            )
        Runtime.enrol()
        fitted, encoded = self.flatten()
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
            logger.debug("refusing an ONNX export the converter rejected")
            raise errors.ArtifactError(
                f"ONNX export is not supported for model "
                f"'{bundle.info.model}': {error}. " + lowering.SCAFFOLD
            ) from error
        if encoded:
            entry = model.metadata_props.add()
            entry.key, entry.value = MARKER, "1"
        destination = pathlib.Path(path)
        durability.disk.write(destination, model.SerializeToString())
        logger.info("exported the pipeline as an ONNX graph")
        return destination

    def feed(self, frame: pandas.DataFrame) -> dict[str, numpy.ndarray]:
        """Builds the exported graph's inputs from a validated frame.

        Args:
            frame: Incoming rows.

        Returns:
            One column array of shape (rows, 1) per input, keyed by column
            name: float32 for numeric columns (values that are not numbers
            and infinite values become NaN, as `columns.Quantitative.floating`
            does in the pipeline) and strings for categorical ones, with rare
            levels replaced by their tokens (as the pipeline's
            `anonymity.Mask` does), missing categories by the missing token,
            and levels a one-hot encoder groups as infrequent, or has not
            seen, by `lowering.SENTINEL`.

        Raises:
            ArtifactError: When the pipeline's masks or infrequent grouping
                cannot be applied before the graph (see `lowering.Graph`).
        """
        prepared = self.bundle.prepare(frame).copy()
        graph = lowering.Graph.unwrap(self.bundle.pipeline)
        found = graph.masks()
        graph.agree(found)
        for mask, names in found:
            covered = mask.transform(prepared[names])
            for column, key in zip(names, covered.columns, strict=True):
                prepared[column] = covered[key]
        schema = self.bundle.schema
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
        for column, apart in graph.grouping().items():
            values = inputs[column]
            inputs[column] = numpy.where(
                numpy.isin(values, list(apart)), values, lowering.SENTINEL
            )
        return inputs


class Gate:
    """The divergence gate on an exported graph, and its manifest.

    Attributes:
        bundle: The `Bundle` the graph came from.
    """

    def __init__(self, bundle: Any) -> None:
        """Binds the bundle.

        Args:
            bundle: The `Bundle` the graph came from.
        """
        self.bundle = bundle

    @staticmethod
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
            logger.debug("refusing %d held-out rows, fewer than %d", rows, ROWS)
            raise errors.BlockedError(
                f"the ONNX divergence gate needs at least {ROWS} rows held "
                f"out from training to rule out a {RATE:.0%} divergence rate "
                f"at {CONFIDENCE:.0%} confidence; got {rows}"
            )
        return frame

    def decode(self, session: Any, labels: numpy.ndarray) -> numpy.ndarray:
        """Maps integer class codes back to labels for a graph trained on them.

        Args:
            session: The ONNX runtime session of the graph.
            labels: The graph's label output.

        Returns:
            The class labels when the graph carries the code marker, else
            `labels` as an array.
        """
        meta = session.get_modelmeta().custom_metadata_map
        if meta.get(MARKER) == "1":
            decoded: numpy.ndarray = numpy.asarray(
                self.bundle.classes, dtype=object
            )[numpy.asarray(labels).astype(int)]
            return decoded
        return numpy.asarray(labels)

    def verify(
        self,
        path: str | pathlib.Path,
        frame: pandas.DataFrame | None,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> dict[str, float]:
        """Blocks a graph whose predictions diverge from the native model.

        The gate scores held-out rows with both the graph and the in-process
        pipeline. Classes may disagree only on rows whose native top-two
        probability margin is within twice `tolerance`, the most a
        difference of `tolerance` per class can move the decision.

        Args:
            path: The ONNX file.
            frame: Held-out rows to compare on, at least `ROWS` of them;
                None (no rows given) blocks.
            tolerance: Largest allowed difference; a larger value is the
                override.

        Returns:
            `rows`, `max_difference` (largest absolute probability
            difference, or for regression the largest absolute difference
            relative to the larger of the largest absolute value and 1) and
            `label_agreement` (share of identical predicted labels, 1.0 for
            regression).

        Raises:
            BlockedError: With no rows or fewer than `ROWS`, when the
                difference exceeds `tolerance` or is NaN, or when a label
                differs on a row whose margin exceeds twice `tolerance`.
        """
        held = self.enough(frame)
        rows = len(held)
        session = Runtime.load().runtime.InferenceSession(str(path))
        outputs = session.run(None, Exporter(self.bundle).feed(held))
        model = self.bundle.pipeline
        prepared = self.bundle.prepare(held)
        agreement, disagreements = 1.0, 0
        if self.bundle.classes is not None:
            expected = numpy.asarray(model.predict_proba(prepared))
            difference = float(
                numpy.abs(numpy.asarray(outputs[1]) - expected).max()
            )
            agrees = self.decode(session, outputs[0]).astype(str) == (
                numpy.asarray(model.predict(prepared)).astype(str)
            )
            agreement = float(numpy.mean(agrees))
            ranked = numpy.sort(expected, axis=1)
            clear = ranked[:, -1] - ranked[:, -2] > 2 * tolerance
            disagreements = int(numpy.sum(clear & ~agrees))
        else:
            expected = numpy.asarray(model.predict(prepared), dtype=float)
            scale = max(float(numpy.abs(expected).max()), 1.0)
            difference = float(
                numpy.abs(numpy.asarray(outputs[0]).ravel() - expected).max()
                / scale
            )
        if not difference <= tolerance:
            logger.info("blocked an ONNX graph whose outputs diverge")
            raise errors.BlockedError(
                f"the ONNX graph differs from the pipeline by "
                f"{difference:.2e} on {rows} held-out rows (tolerance "
                f"{tolerance:.1e})"
            )
        if disagreements:
            logger.info("blocked an ONNX graph whose labels diverge")
            raise errors.BlockedError(
                f"the ONNX graph's labels differ from the pipeline's on "
                f"{disagreements} of {rows} held-out rows whose margin "
                f"exceeds {2 * tolerance:.1e}"
            )
        logger.info("the ONNX graph agrees on %d held-out rows", rows)
        return {
            "rows": float(rows),
            "max_difference": difference,
            "label_agreement": agreement,
        }

    def record(
        self,
        path: pathlib.Path,
        report: dict[str, float] | None,
        tolerance: float,
    ) -> pathlib.Path:
        """Writes the export manifest beside the graph.

        The manifest names the graph by digest and says whether the
        divergence gate passed on it or was skipped on request.

        Args:
            path: The ONNX file.
            report: What `verify` returned, or None when the check was
                skipped.
            tolerance: The tolerance the gate used.

        Returns:
            The manifest's path: the graph's path with `MANIFEST` appended.
        """
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        document = {
            "graph_sha256": f"sha256:{digest}",
            "model_name": self.bundle.info.model,
            "verified": report is not None,
            "tolerance": tolerance,
            "rows": None if report is None else int(report["rows"]),
            "max_difference": (
                None if report is None else report["max_difference"]
            ),
            "label_agreement": (
                None if report is None else report["label_agreement"]
            ),
        }
        manifest = path.with_name(path.name + MANIFEST)
        content = json.dumps(document, indent=2, sort_keys=True) + "\n"
        durability.disk.write(manifest, content.encode("utf-8"))
        return manifest
