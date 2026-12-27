"""The baseline claim as a registered claim of a charter run.

The comparison is "the model rule has a higher net benefit than the current
process over the charter's cost range" (`baseline`). In a run it works like
this:

1. A rule is frozen on the exploration rows `X` before `C` is opened: a
   standardised logistic regression on the numeric features of the run,
   fitted with the run seed, acting where its probability reaches the cost
   model's implied threshold. Its fitted parameters are hashed.
2. The registration (cost-model hash, rule hash, level, range) is written to
   the ledger as a `claim` row by hash (`Claim.rig`), and `Evaluator`
   evaluates it once.
3. The runner receives the frame `C` releases for the confirmation, in the
   same opening, and tests both ends of the cost range.

By default the claim is about this frozen rule, not about the model the run
goes on to select and train later; the later model is judged on the locked
test set. With `data.baseline_subject = "selected_model"` the claim is about
the selected model instead: the opening of `C` is deferred until the
selection is frozen (`selection.frozen`), the registration hashes the
selection (model, strategy, parameters, trial and the split it was made on),
and the logistic rule above is reported next to it as the default reference. The
selection of outcomes on `X` and on the rows set aside for a missing target is
checked on those rows (`C` has no unlabeled rows, they are removed before the
split), and a flag there makes the claim `not_issued` without a test.

The tier a baseline claim may reach is capped by `provenance.Filling.grade`: an
unsigned charter with an LLM-filled field, or a cost that came from data or a
template, leaves it `unverified`. The cap is read from `framing_draft.json`
when the data spec names it.

Limits. The level of this claim is the charter's `alpha_confirm`, spent on
this one claim; the guarantee of the bivariate family is separate and no
joint correction across the two is claimed. The default rule is a plain linear
model: a claim that it beats the current process says nothing about a better
model. The selected-model mode is valid because the selection used `X`
only; a selection that read `C` would void it.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
from typing import Any
from typing import cast
from typing import Protocol
from typing import Self

import numpy
import pandas
from sklearn import linear_model

from scmle.assurance.framing import baseline
from scmle.assurance.framing import costs
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import explore
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing

logger = logging.getLogger(__name__)

DOCUMENT = "baseline_report.json"
SELECTED = "selected_model"
FROZEN = "frozen_rule"
PROVENANCE = "framing_provenance.json"
KIND = "baseline"
RIDGE = 1.0
MIN_OUTCOME_CLASSES = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Regression:
    """A linear rule fixed on `X`.

    Attributes:
        columns: Numeric feature names, in order.
        medians: Value that replaces a missing entry.
        means: Column means used to standardise.
        scales: Column scales used to standardise (never zero).
        coefficients: Logistic coefficients on the standardised columns.
        intercept: Logistic intercept.
        cut: Probability at which the rule acts (the cost model's threshold).
    """

    columns: tuple[str, ...]
    medians: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    cut: float

    @classmethod
    def solidify(
        cls,
        features: pandas.DataFrame,
        outcome: Sequence[float],
        columns: Sequence[str],
        cut: float,
        seed: int,
    ) -> Self:
        """Fits the rule on exploration rows with an observed outcome.

        Args:
            features: Exploration rows.
            outcome: Outcome of each row, 0 or 1, NaN where unobserved.
            columns: Candidate numeric feature names. Names absent from
                `features` are dropped.
            cut: Probability at which the rule acts.
            seed: Seed of the logistic regression.

        Returns:
            The frozen rule, with medians, means and scales taken over all
            exploration rows and the regression fitted on the observed ones.

        Raises:
            ConfigError: If none of `columns` is present in `features`, or
                the observed outcomes contain fewer than two classes.
        """
        names = tuple(c for c in columns if c in features.columns)
        if not names:
            logger.debug("refused a baseline rule with no numeric feature")
            raise errors.ConfigError(
                "the baseline claim needs at least one numeric feature to "
                "freeze a rule on the exploration rows"
            )
        y = numpy.asarray(outcome, dtype=float)
        seen = ~numpy.isnan(y)
        if len(numpy.unique(y[seen])) < MIN_OUTCOME_CLASSES:
            logger.debug("refused a baseline rule with one outcome class")
            raise errors.ConfigError(
                "the baseline claim needs both outcome classes in the "
                "exploration rows"
            )
        raw = (
            features.loc[:, list(names)]
            .apply(pandas.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )
        medians = numpy.nanmedian(raw, axis=0)
        medians = numpy.where(numpy.isnan(medians), 0.0, medians)
        filled = numpy.where(numpy.isnan(raw), medians, raw)
        means = filled.mean(axis=0)
        scales = filled.std(axis=0)
        scales = numpy.where(scales == 0.0, 1.0, scales)
        model = linear_model.LogisticRegression(
            C=RIDGE, max_iter=1000, random_state=seed
        )
        model.fit(((filled - means) / scales)[seen], y[seen])
        return cls(
            columns=names,
            medians=tuple(float(v) for v in medians),
            means=tuple(float(v) for v in means),
            scales=tuple(float(v) for v in scales),
            coefficients=tuple(float(v) for v in model.coef_[0]),
            intercept=float(cast("numpy.ndarray", model.intercept_)[0]),
            cut=float(cut),
        )

    def describe(self) -> dict[str, Any]:
        """Describes the rule in the form that is hashed.

        Returns:
            A JSON-ready mapping of the rule kind, the ridge strength, the
            columns and the fitted parameters (rounded to 12 places), and
            the cut.
        """
        return {
            "kind": "standardised_logistic",
            "ridge": RIDGE,
            "columns": list(self.columns),
            "medians": [round(v, 12) for v in self.medians],
            "means": [round(v, 12) for v in self.means],
            "scales": [round(v, 12) for v in self.scales],
            "coefficients": [round(v, 12) for v in self.coefficients],
            "intercept": round(self.intercept, 12),
            "cut": self.cut,
        }

    def matrix(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Builds the standardised design matrix for any rows.

        Args:
            features: Rows holding every column of the rule. Entries that
                are missing or not numeric are replaced by the medians.

        Returns:
            An array with one row per input row and one column per rule
            column, centred by `means` and divided by `scales`.
        """
        raw = (
            features[list(self.columns)]
            .apply(pandas.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )
        raw = numpy.where(numpy.isnan(raw), numpy.asarray(self.medians), raw)
        standardised: numpy.ndarray = (
            raw - numpy.asarray(self.means)
        ) / numpy.asarray(self.scales)
        return standardised

    def actions(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Computes the actions of the rule on any rows.

        Args:
            features: Rows holding every column of the rule.

        Returns:
            1.0 for each row whose predicted probability reaches `cut`,
            otherwise 0.0.
        """
        score = self.matrix(features) @ numpy.asarray(self.coefficients)
        probability = 1.0 / (1.0 + numpy.exp(-(score + self.intercept)))
        flags: numpy.ndarray = (probability >= self.cut).astype(float)
        return flags


class Rule(Protocol):
    """What the claim needs of the rule it is about."""

    def describe(self) -> dict[str, Any]:
        """Describes the rule in the form that is hashed.

        Returns:
            A JSON-ready mapping that identifies the rule.
        """
        ...

    def actions(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Computes the actions of the rule on any rows.

        Args:
            features: Rows to act on.

        Returns:
            1.0 for each row the rule acts on, otherwise 0.0.
        """
        ...


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Selection:
    """The model a run selected, as the rule of the claim.

    The model was chosen and fitted on the development rows (never on `C`)
    and the selection was frozen before the claim was registered. `identity`
    names the choice and the data it was made on; its hash is part of the
    registration.

    Attributes:
        pipeline: The fitted candidate with `predict_proba` and `classes_`.
        positive: The positive class label.
        cut: Probability at which the model acts (the cost model's
            implied threshold).
        identity: Model name, strategy, parameters, trial id and the split
            fingerprint the selection was made on.
    """

    pipeline: Any
    positive: Any
    cut: float
    identity: Mapping[str, Any]

    @staticmethod
    def jsonable(document: Mapping[str, Any]) -> dict[str, Any]:
        """Round-trips a document through JSON.

        The hashed document is then the one that is written.

        Args:
            document: The document to convert. Values JSON cannot encode are
                converted with `str`.

        Returns:
            A plain dict with sorted keys, built from JSON types only.
        """
        return dict(
            json.loads(json.dumps(document, default=str, sort_keys=True))
        )

    def describe(self) -> dict[str, Any]:
        """Describes the rule in the form that is hashed.

        Returns:
            A JSON-ready mapping of the kind, the selection identity, the
            cut, and `selection_sha256`, the digest of the identity.
        """
        document = self.jsonable(
            {"kind": SELECTED, **self.identity, "cut": self.cut}
        )
        document["selection_sha256"] = signing.Signer.digest(
            self.jsonable(self.identity)
        )
        return document

    def actions(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Computes the actions of the selected model on any rows.

        Args:
            features: Rows to score with the fitted pipeline.

        Returns:
            1.0 for each row whose predicted probability of the positive
            class reaches `cut`, otherwise 0.0.
        """
        classes = list(self.pipeline.classes_)
        column = classes.index(self.positive)
        probability = numpy.asarray(self.pipeline.predict_proba(features))[
            :, column
        ]
        return (probability >= self.cut).astype(float)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Claim:
    """The registered baseline claim and what testing it on `C` needs.

    Attributes:
        rule: The rule the claim is about: the one frozen on `X`, or the
            model the run selected.
        description: The rule's description, as registered.
        reference: The frozen logistic rule reported next to a selected
            model as the default declared reference (descriptive), or None.
        guard: The evaluator of the registered claim.
        model: The charter's cost model.
        column: Column of the current process's 0/1 decisions.
        group: Entity column for the cluster-robust error, or None (each
            row is then its own cluster).
        classes: The target's classes in coding order; the last is
            positive.
        selection: Selective-label finding on `X` and the unlabeled rows
            (`baseline.Selectivity.encode()`), with the `flagged` key.
        ceiling: Highest tier the inputs allow.
        seed: The run seed.
    """

    rule: Rule
    description: Mapping[str, Any]
    reference: Regression | None
    guard: baseline.Evaluator
    model: costs.Tariff
    column: str
    group: str | None
    classes: Sequence[Any]
    selection: Mapping[str, Any]
    ceiling: qualification.Tier
    seed: int

    @classmethod
    def rig(
        cls,
        *,
        rule: Rule,
        reference: Regression | None = None,
        model: costs.Tariff,
        alpha: float,
        column: str,
        group: str | None,
        classes: Sequence[Any],
        selection: Mapping[str, Any],
        ceiling: qualification.Tier,
        seed: int,
    ) -> confirm.Docket:
        """Registers the baseline claim and returns the runner that tests it.

        Args:
            rule: The rule the claim is about.
            reference: The frozen logistic rule reported next to a selected
                model, or None.
            model: The charter's cost model.
            alpha: The confirmation level.
            column: Column of the current process's 0/1 decisions.
            group: Entity column for the cluster-robust error, or None.
            classes: The target's classes in coding order.
            selection: Selective-label finding on `X`, with the `flagged`
                key.
            ceiling: Highest tier the inputs allow.
            seed: The run seed.

        Returns:
            A runner holding the one registered claim and the method that
            evaluates it on the frame released for confirmation. That method
            writes the report document `baseline_report.json` and reports
            the claim's status; with a flagged `selection` it runs no test.
        """
        description = rule.describe()
        registration = baseline.Registration.freeze(model, description, alpha)
        claim = cls(
            rule=rule,
            description=description,
            reference=reference,
            guard=baseline.Evaluator(registration),
            model=model,
            column=column,
            group=group,
            classes=classes,
            selection=selection,
            ceiling=ceiling,
            seed=seed,
        )
        commitment = confirm.Commitment(
            identifier=baseline.CLAIM_ID,
            kind=KIND,
            statement=(
                "net benefit of the frozen rule exceeds net benefit of the "
                f"current process over thresholds [{model.low:.4f}, "
                f"{model.high:.4f}]"
            ),
            sha256=registration.digest,
        )
        logger.info("registered the baseline claim before C is opened")
        return confirm.Docket(registered=(commitment,), run=claim.judge)

    def judge(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> confirm.Output:
        """Tests the registered claim on the rows released for confirmation.

        Args:
            features: Confirmation features.
            target: Confirmation target.

        Returns:
            The status of the claim and the report document; with a flagged
            `selection` no test is run.
        """
        if self.selection["flagged"]:
            document = self.guard.registration.refused(self.selection)
        else:
            y = (
                explore.Target(values=target, classification=True)
                .vectorize(classes=self.classes)
                .to_numpy(float)
            )
            clusters = (
                features[self.group].astype(str).to_numpy()
                if self.group and self.group in features.columns
                else numpy.arange(len(features))
            )
            report = self.guard.evaluate(
                y,
                self.rule.actions(features),
                features[self.column].to_numpy(dtype=float),
                clusters,
                rule=self.description,
                model=self.model,
                input_tier=self.ceiling,
                seed=self.seed,
            )
            document = report.encode()
        document["rule"] = self.description
        if self.reference is not None:
            document["reference_rule"] = self.reference.describe()
            if not self.selection["flagged"]:
                document["reference_agreement"] = float(
                    numpy.mean(
                        self.reference.actions(features)
                        == self.rule.actions(features)
                    )
                )
        document["selection_on_x"] = dict(self.selection)
        document["tier_ceiling"] = self.ceiling.value
        document = Selection.jsonable(document)
        return confirm.Output(
            statuses={baseline.CLAIM_ID: str(document["status"])},
            documents={DOCUMENT: document},
        )
