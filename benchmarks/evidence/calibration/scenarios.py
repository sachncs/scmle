"""The registry of C3 calibration scenarios and what it leaves out.

`SCENARIOS` pairs every simulated world (`intervals`, `effects`,
`resampling`, `worlds`) with the product surface it calls and the checks
that judge its records. `NOT_MEASURED` names, by path, the product
intervals and tests no scenario calibrates; while it names any, the row is
`partial`. `LIMITS` names what is not a product surface.
"""

import functools

from benchmarks.evidence import coverage
from benchmarks.evidence import worlds
from benchmarks.evidence.calibration import checks
from benchmarks.evidence.calibration import effects
from benchmarks.evidence.calibration import intervals
from benchmarks.evidence.calibration import resampling
from benchmarks.evidence.calibration import targets
from scmle.assurance.admissibility import leakage
from scmle.causal.identification import rd
from scmle.contracts import tasks
from scmle.evaluation import confidence
from scmle.evaluation import conformal
import scmle.evaluation.coverage
from scmle.evaluation.parameter_estimation import declaration

EVALUATION = "scmle/evaluation/"
CONFORMAL = EVALUATION + "conformal.py:"
ESTIMATION = EVALUATION + "parameter_estimation/estimate.py:Estimator.infer"
RD = "scmle/causal/identification/rd.py:Estimate.fit"
SLICED = EVALUATION + "coverage.py:Coverage."
IDENTIFICATION = "scmle/causal/identification/"
OVERID = IDENTIFICATION + "overid.py:Instruments."
LEAKAGE = "scmle/assurance/admissibility/leakage/"
FLOOR = conformal.DEFAULT_COVERAGE - scmle.evaluation.coverage.SLICE_MARGIN
HOLM = 1 - (1 - (1 - checks.LEVEL) / len(effects.GROUPS)) ** len(effects.GROUPS)
BOOTSTRAP = EVALUATION + "bootstrap.py:Uncertainty.compute"
DID = IDENTIFICATION + "did.py:"
ESTIMATION_ROOT = EVALUATION + "parameter_estimation/"
FDR = "scmle/assurance/ledger/online_fdr/rules.py:"
MONITORS = "scmle/monitoring/sequential_tests.py:"
SCREEN = "scmle/assurance/admissibility/screen/"
# The bootstrap interval beyond `coverage.run`'s task defaults: every other
# (world, metric) pair of the binary, multiclass and regression tasks under
# rows, groups and blocks (`resampling.METRICS`).
# Every (task, metric) pair of the other tasks, each on its world's one
# resampling unit (`targets.unit`).
# Task types the bootstrap interval runs for (`diagnostics.EVERYTHING`)
# that no world of `resampling` or `targets` simulates.
UNBOOTSTRAPPED = tuple(
    task
    for task in tasks.Task
    if all(world.task is not task for world in resampling.WORLDS.values())
    and task not in targets.TASKS
)
UNITS = ("rows", "groups", "blocks")
# For each task of `targets`, the resampling units its world does not run.
UNRESAMPLED = tuple(
    (task, tuple(u for u in UNITS if u != targets.unit(task)))
    for task in targets.TASKS
)
# Product intervals and tests no scenario calibrates, `path:name` and what;
# while any is listed the row is `partial`, never `pass`.
NOT_MEASURED: tuple[tuple[str, str], ...] = (
    (
        BOOTSTRAP,
        "; ".join(
            f"{task.value} metrics under "
            + " or ".join(u.removesuffix("s") for u in units)
            + " resampling"
            for task, units in UNRESAMPLED
        )
        + "".join(
            f"; the metrics of the {task.value} task" for task in UNBOOTSTRAPPED
        ),
    ),
)
# Not a product surface, so it never makes the row partial.
LIMITS = (
    "real data: every scenario is simulated",
    (
        "user-registered metrics: the bootstrap of a metric outside the "
        "stock catalog (`metrics.DEFAULT_METRICS`) is not simulated"
    ),
)
RULES = (
    ("lond", "e-lond", "Lond"),
    ("lord", "lord++", "Lord"),
    ("saffron", "saffron", "Saffron"),
)
ANYTIME = 1 - worlds.ALPHA
PROPENSITY: tuple[declaration.EstimatorKind, ...] = (
    "ipw_ate",
    "aipw_ate",
)
REGRESSION: tuple[declaration.EstimatorKind, ...] = (
    "linear",
    "logistic",
)


def judged(
    name: str, nominal: float, location: str = ""
) -> tuple[checks.Check, ...]:
    """The size and rank checks of one reported p-value."""
    return (
        checks.Rate(f"{name}.rejected", nominal, 1, location),
        checks.Uniform(f"{name}.rank", location),
    )


def null(nominal: float) -> tuple[checks.Check, ...]:
    """The size and rank checks of a scenario's single test."""
    return (checks.Rate("rejected", nominal, 1), checks.Uniform("rank"))


SCENARIOS: tuple[checks.Scenario, ...] = (
    *(
        checks.Scenario(
            f"bootstrap.{family}",
            EVALUATION + "bootstrap.py:Uncertainty.compute",
            functools.partial(resampling.resample, family=family),
            (checks.Rate("covered", checks.LEVEL, -1),),
        )
        for family in coverage.FAMILIES
    ),
    checks.Scenario(
        "conformal.regression",
        CONFORMAL + "Regression.interval",
        intervals.conform,
        (
            checks.Rate(
                "covered",
                intervals.attained(
                    intervals.CALIBRATION, conformal.DEFAULT_COVERAGE
                ),
                -1,
            ),
            checks.Uniform("rank"),
        ),
    ),
    checks.Scenario(
        "conformal.sets",
        CONFORMAL + "Classification.sets",
        intervals.classify,
        (
            checks.Rate(
                "covered",
                intervals.attained(
                    intervals.CALIBRATION, conformal.DEFAULT_COVERAGE
                ),
                -1,
            ),
            checks.Rate(
                "conditional",
                intervals.mondrian(),
                -1,
                CONFORMAL + "Classification.margins",
            ),
            checks.Uniform("rank"),
        ),
    ),
    checks.Scenario(
        "conformal.weighted",
        CONFORMAL + "Regression.reweight",
        intervals.reweight,
        (checks.Rate("covered", conformal.DEFAULT_COVERAGE, -1),),
    ),
    checks.Scenario(
        "conformal.cvplus",
        EVALUATION + "cv_plus.py:Ensemble.interval",
        intervals.crossfit,
        (checks.Rate("covered", conformal.DEFAULT_COVERAGE, -1),),
    ),
    checks.Scenario(
        "validation.interval",
        EVALUATION + "confidence.py:Folds.bound",
        functools.partial(intervals.validate, nested=False),
        (checks.Rate("covered", confidence.LEVEL, -1),),
    ),
    checks.Scenario(
        "validation.nested",
        EVALUATION + "confidence.py:Nested.interval",
        functools.partial(intervals.validate, nested=True),
        (checks.Rate("covered", confidence.LEVEL, -1),),
    ),
    checks.Scenario(
        "rd.effect",
        RD,
        effects.jump,
        (
            checks.Rate("covered", checks.LEVEL, -1),
            *judged(
                "balance", 1 - checks.LEVEL, RD + " (balance, discontinuity)"
            ),
            *judged("left", 1 - checks.LEVEL, RD + " (placebos, falsify)"),
            *judged("right", 1 - checks.LEVEL, RD + " (placebos, falsify)"),
            *judged(
                "density", 1 - checks.LEVEL, RD + " (density_p, binomtest)"
            ),
        ),
    ),
    checks.Scenario(
        "did.effect",
        "scmle/causal/identification/did.py:Estimate.fit",
        effects.adopt,
        (
            checks.Rate("covered", checks.LEVEL, -1),
            *judged(
                "pretrend",
                1 - checks.LEVEL,
                "scmle/causal/identification/did.py:Study.pretest",
            ),
        ),
    ),
    checks.Scenario(
        "aipw.frozen",
        IDENTIFICATION + "aipw.py:Nuisances.estimate",
        effects.augment,
        (
            checks.Rate("covered", checks.LEVEL, -1),
            checks.Rate("treated.covered", checks.LEVEL, -1),
        ),
    ),
    checks.Scenario(
        "iv.strong",
        IDENTIFICATION + "iv.py:Estimate.fit",
        functools.partial(effects.identify, strength=effects.STRONG),
        (
            checks.Rate("covered", checks.LEVEL, -1),
            checks.Rate("wald.covered", checks.LEVEL, -1),
            checks.Rate(
                "anderson.covered",
                checks.LEVEL,
                -1,
                IDENTIFICATION + "iv.py:Region.invert",
            ),
        ),
    ),
    checks.Scenario(
        "iv.weak",
        IDENTIFICATION + "iv.py:Estimate.fit",
        functools.partial(effects.identify, strength=effects.WEAK),
        (
            checks.Rate("covered", checks.LEVEL, -1),
            checks.Rate(
                "anderson.covered",
                checks.LEVEL,
                -1,
                IDENTIFICATION + "iv.py:Region.invert",
            ),
        ),
    ),
    checks.Scenario(
        "overid.valid",
        OVERID + "sargan",
        effects.overidentify,
        (
            *judged("sargan", 1 - checks.LEVEL, OVERID + "sargan"),
            *judged("hansen", 1 - checks.LEVEL, OVERID + "hansen"),
        ),
    ),
    checks.Scenario(
        "synth.placebo",
        IDENTIFICATION + "synth.py:estimate",
        effects.donate,
        null(1 - checks.LEVEL),
    ),
    checks.Scenario(
        "randomized.effect",
        "scmle/causal/identification/run/adjustment.py:Experiment.estimate",
        effects.randomize,
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    checks.Scenario(
        "subgroups.null",
        "scmle/causal/identification/run/strata.py:stratify",
        effects.divide,
        (
            checks.Rate("rejected", HOLM, 1),
            checks.Rate("covered", checks.LEVEL, -1),
            checks.Uniform("rank"),
        ),
    ),
    *(
        checks.Scenario(
            f"{kind.removesuffix('_ate')}.effect",
            f"{ESTIMATION} ({kind})",
            functools.partial(
                effects.weigh, estimator=kind, effect=effects.EFFECT
            ),
            (checks.Rate("covered", checks.LEVEL, -1),),
        )
        for kind in PROPENSITY
    ),
    *(
        checks.Scenario(
            f"{kind.removesuffix('_ate')}.null",
            f"{ESTIMATION} ({kind})",
            functools.partial(effects.weigh, estimator=kind, effect=0.0),
            null(1 - checks.LEVEL),
        )
        for kind in PROPENSITY
    ),
    *(
        checks.Scenario(
            f"{kind}.slopes",
            f"{ESTIMATION} ({kind})",
            functools.partial(effects.fit, estimator=kind),
            (checks.Rate("covered", checks.LEVEL, -1), *null(1 - checks.LEVEL)),
        )
        for kind in REGRESSION
    ),
    checks.Scenario(
        "bayesian.prior",
        f"{ESTIMATION} (bayesian_linear)",
        effects.sample,
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    checks.Scenario(
        "leakage.skill",
        LEAKAGE + "skill.py:Skill.probe",
        functools.partial(intervals.probe, grouped=False),
        null(leakage.CERTIFIED.alpha),
    ),
    checks.Scenario(
        "leakage.grouped",
        LEAKAGE + "skill.py:Skill.probe",
        functools.partial(intervals.probe, grouped=True),
        null(leakage.CERTIFIED.alpha),
    ),
    checks.Scenario(
        "leakage.missingness",
        LEAKAGE + "missingness.py:Missingness.test",
        intervals.gap,
        null(leakage.CERTIFIED.alpha),
    ),
    checks.Scenario(
        "screen.null",
        "scmle/assurance/admissibility/screen/scanner.py:Scanner.screen",
        intervals.scan,
        # Benjamini-Yekutieli over discrete permutation p-values: under the
        # global null its familywise rate is at most alpha, an FDR bound.
        (checks.Rate("rejected", leakage.CERTIFIED.alpha, 1, exact=False),),
    ),
    *(
        checks.Scenario(
            f"slices.{name}",
            SLICED + "stratify",
            functools.partial(
                intervals.partition, conformed=name == "conformal"
            ),
            (
                checks.Rate(
                    "coverage.flagged",
                    intervals.holm(
                        intervals.SLICE_ROWS,
                        conformal.DEFAULT_COVERAGE,
                        intervals.SLICES,
                        intervals.CALIBRATION if name == "conformal" else None,
                    ),
                    1,
                ),
                checks.Rate(
                    "floor.flagged",
                    intervals.holm(
                        intervals.SLICE_ROWS,
                        FLOOR,
                        intervals.SLICES,
                        intervals.CALIBRATION if name == "conformal" else None,
                    ),
                    1,
                    SLICED + "undercovered",
                ),
            ),
        )
        for name in ("boundary", "conformal")
    ),
    *(
        checks.Scenario(
            f"bootstrap.{world}.{name}",
            f"{BOOTSTRAP} ({name}, {world})",
            functools.partial(resampling.measure, world=world, name=name),
            (checks.Rate("covered", checks.LEVEL, -1),),
        )
        for world, name in resampling.METRICS
    ),
    *(
        checks.Scenario(
            f"bootstrap.{task.value}.{name}",
            f"{BOOTSTRAP} ({name}, {task.value}, {targets.unit(task)})",
            functools.partial(targets.measure, task=task, name=name),
            (
                checks.Rate(
                    "covered",
                    checks.LEVEL,
                    -1,
                    exact=(task, name) != (tasks.Task.RANKING, "mrr"),
                ),
            ),
        )
        for task, name in targets.METRICS
    ),
    checks.Scenario(
        "bootstrap.ranking.mrr.sparse",
        f"{BOOTSTRAP} (mrr, ranking, groups, relevance cut at targets.SPARSE)",
        functools.partial(
            targets.measure,
            task=tasks.Task.RANKING,
            name="mrr",
            cuts=targets.SPARSE,
        ),
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    checks.Scenario(
        "did.study",
        DID + "Panel.study",
        worlds.effects,
        (
            checks.Rate("event.covered", checks.LEVEL, -1),
            *judged("joint", 1 - checks.LEVEL),
        ),
    ),
    checks.Scenario(
        "did.magnitudes",
        DID + "Estimate.sensitivity",
        worlds.drift,
        (checks.Rate("covered", checks.LEVEL, -1, exact=False),),
    ),
    checks.Scenario(
        "rd.bandwidths",
        IDENTIFICATION + "rd.py:Cutoff.falsify",
        worlds.bandwidths,
        tuple(
            checks.Rate(f"{multiple}.covered", checks.LEVEL, -1)
            for multiple in rd.SENSITIVITY_MULTIPLES
        ),
    ),
    checks.Scenario(
        "hierarchical.slopes",
        ESTIMATION_ROOT + "hierarchical.py:Hierarchical.fit",
        worlds.nest,
        (checks.Rate("covered", checks.LEVEL, -1), *null(1 - checks.LEVEL)),
    ),
    checks.Scenario(
        "continuous.dose",
        ESTIMATION_ROOT + "continuous.py:Continuous.fit",
        worlds.dose,
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    checks.Scenario(
        "sequential.contrast",
        EVALUATION + "sequential/estimator.py:Estimator",
        worlds.sustain,
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    checks.Scenario(
        "sequential.trimmed",
        EVALUATION + "sequential/estimator.py:restrict (crump)",
        functools.partial(worlds.sustain, trimming="crump"),
        (checks.Rate("covered", checks.LEVEL, -1),),
    ),
    *(
        checks.Scenario(
            f"fdr.{name}",
            FDR + kind,
            functools.partial(worlds.discover, rule=rule),
            (
                checks.Rate(
                    "false",
                    float(worlds.RATE),
                    1,
                    exact=False,
                ),
            ),
        )
        for name, rule, kind in RULES
    ),
    checks.Scenario(
        "monitor.betting",
        MONITORS + "Betting",
        worlds.bet,
        (checks.Rate("rejected", worlds.ALPHA, 1, exact=False),),
    ),
    checks.Scenario(
        "monitor.mixture",
        MONITORS + "Mixture",
        worlds.mix,
        (checks.Rate("rejected", worlds.ALPHA, 1, exact=False),),
    ),
    checks.Scenario(
        "monitor.sequence",
        MONITORS + "Confidence",
        worlds.sequence,
        (checks.Rate("covered", ANYTIME, -1, exact=False),),
    ),
    checks.Scenario(
        "monitor.comparison",
        MONITORS + "Comparison",
        worlds.compare,
        (checks.Rate("rejected", worlds.ALPHA, 1, exact=False),),
    ),
    checks.Scenario(
        "anytime.bound",
        "scmle/decision/anytime.py:Stream.bound",
        worlds.bound,
        (checks.Rate("covered", ANYTIME, -1, exact=False),),
    ),
    checks.Scenario(
        "leakage.conditional",
        LEAKAGE + "conditional.py:Conditional.condition",
        worlds.condition,
        null(leakage.CERTIFIED.alpha),
    ),
    checks.Scenario(
        "screen.skill",
        SCREEN + "fitting.py:Bootstrap.temper",
        worlds.temper,
        (checks.Rate("covered", leakage.CERTIFIED.confidence, -1),),
    ),
    checks.Scenario(
        "screen.purity",
        SCREEN + "association.py:Recorded.dominance",
        worlds.purity,
        (
            checks.Rate(
                "covered", leakage.CERTIFIED.confidence, -1, exact=False
            ),
        ),
    ),
)
