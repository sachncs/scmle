"""The old configuration attributes and `Project` keywords (phase 6, 3.5).

The configuration's Python attributes took their single-word stored names
and the remaining compound `Project` keywords took one word. Every old name
still works for one release with a DeprecationWarning, and the old and the
new spelling give the same configuration and the same configuration hash.
"""

import warnings

import pandas
import pytest

from scmle.api import keywords
from scmle.api import project
from scmle.contracts import errors
from scmle.contracts import tasks

# Old field names, as keyword arguments, for every renamed field.
OLD = {
    "data": {
        "uri": "d.csv",
        "target": "y",
        "id_columns": ["i"],
        "group_column": "g",
        "time_column": "t",
        "time_as_feature": True,
        "excluded_columns": ["e"],
        "unavailable_at_prediction": ["u"],
        "feature_delays": {"x": 2},
        "sensitive_columns": ["s"],
        "monotonic_constraints": {"x": 1},
        "weight_column": "w",
        "text_encoding": "embedding",
        "embedding_model": "m",
        "reference_uri": "r.csv",
        "pseudo_label_confidence": 0.8,
    },
    "task": "regression",
    "validation": {
        "strategy": "rolling",
        "test_fraction": 0.3,
        "embargo_rows": 1,
        "horizon_rows": 5,
        "window_rows": 20,
    },
    "resources": {
        "time_budget_seconds": 600,
        "memory_limit_gb": 4.0,
        "cpu_limit": 2,
        "cluster_address": "ray://h",
    },
    "search": {"top_models": 1, "configs_per_model": 4, "prune_fraction": 0.2},
    "strategies": {"top_models": 0},
    "models": {
        "exclude_models": ["a"],
        "exclude_families": ["b"],
        "experimental_models": ["c"],
    },
    "selection": {
        "max_model_mb": 5.0,
        "max_p95_latency_ms": 9.0,
        "latency_safety_factor": 1.5,
        "max_candidates_checked": 3,
        "tie_breaker": "lower_variance",
        "tie_tolerance": 0.1,
        "bayesian_confidence": 0.9,
        "nested_cv": True,
        "bias_variance_replicates": 2,
        "sensitivity_repeats": 3,
        "pareto_tolerance": 0.2,
    },
    "decision": {
        "threshold_objective": "cost",
        "false_positive_cost": 2.0,
        "false_negative_cost": 3.0,
    },
    "fairness": {
        "trigger_gap": 0.1,
        "min_reduction": 0.4,
        "max_accuracy_cost": 0.02,
    },
    "problem": {"success_criteria": {"rmse": 1.0}},
    "leakage_policy": "block",
    "charter_path": "c.json",
    "ledger_rule": "saffron",
    "confirmation_rule": "holm",
    "leakage_attestations": "a.json",
}

NEW = {
    "data": {
        "uri": "d.csv",
        "target": "y",
        "identifiers": ["i"],
        "group": "g",
        "time": "t",
        "temporal": True,
        "excluded": ["e"],
        "unavailable": ["u"],
        "delays": {"x": 2},
        "sensitive": ["s"],
        "monotonic": {"x": 1},
        "weight": "w",
        "encoding": "embedding",
        "embedder": "m",
        "reference": "r.csv",
        "confidence": 0.8,
    },
    "task": "regression",
    "validation": {
        "strategy": "rolling",
        "test": 0.3,
        "embargo": 1,
        "horizon": 5,
        "window": 20,
    },
    "resources": {
        "budget": 600,
        "memory": 4.0,
        "cpu": 2,
        "cluster": "ray://h",
    },
    "search": {"leaders": 1, "configurations": 4, "discard": 0.2},
    "strategies": {"leaders": 0},
    "models": {"models": ["a"], "families": ["b"], "experimental": ["c"]},
    "selection": {
        "size": 5.0,
        "latency": 9.0,
        "headroom": 1.5,
        "depth": 3,
        "tiebreaker": "lower_variance",
        "tolerance": 0.1,
        "credibility": 0.9,
        "nested": True,
        "replicates": 2,
        "repeats": 3,
        "slack": 0.2,
    },
    "decision": {"objective": "cost", "alarm": 2.0, "miss": 3.0},
    "fairness": {"trigger": 0.1, "reduction": 0.4, "cost": 0.02},
    "problem": {"criteria": {"rmse": 1.0}},
    "leakage": "block",
    "charter": "c.json",
    "ledger": "saffron",
    "confirmation": "holm",
    "attestations": "a.json",
}

SECTIONS = {
    "data": tasks.Dataset,
    "validation": tasks.Validation,
    "resources": tasks.Resources,
    "search": tasks.Search,
    "strategies": tasks.Strategies,
    "models": tasks.Candidates,
    "selection": tasks.Selection,
    "decision": tasks.Threshold,
    "fairness": tasks.Parity,
    "problem": tasks.Problem,
}


def build(layout):
    """Builds a configuration from keyword arguments, section by section."""
    sections = {
        name: SECTIONS[name](**body) if name in SECTIONS else body
        for name, body in layout.items()
    }
    return tasks.Config(**sections)


def test_old_keywords_give_the_same_configuration_and_hash():
    with pytest.warns(DeprecationWarning, match="old names are deprecated"):
        old = build(OLD)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        new = build(NEW)
    assert old == new
    assert old.digest() == new.digest()
    assert old.canonize() == new.canonize()


def test_an_old_mapping_gives_the_same_configuration_and_hash():
    with pytest.warns(DeprecationWarning, match="old names"):
        old = tasks.Config.model_validate(OLD)
    assert old == tasks.Config.model_validate(NEW)
    assert old.digest() == build(NEW).digest()


def test_the_old_names_cover_every_renamed_field():
    covered = {
        name for body in OLD.values() if isinstance(body, dict) for name in body
    } | set(OLD)
    for kind in [tasks.Config, *SECTIONS.values()]:
        for old, new in kind.former.items():
            assert new in kind.model_fields, (kind.__name__, new)
            assert old not in kind.model_fields, (kind.__name__, old)
    missing = {
        old
        for kind in [tasks.Config, *SECTIONS.values()]
        for old in kind.former
    } - covered
    # Fields whose values need another task to validate.
    assert missing == {
        "event_column",
        "memory_budget_gb",
        "treatment_column",
        "value_column",
        "seasonal_period",
        "forecast_lags",
        "forecast_windows",
        "forecast_calendar",
        "query_column",
        "ordinal_order",
        "baseline_column",
        "baseline_subject",
        "framing_draft",
        "propensity_column",
        "logged_action_column",
        "ingest_plan",
        "feature_graph",
        "confirmation_failure_policy",
    }


def test_the_new_names_are_single_words():
    for kind in [tasks.Config, *SECTIONS.values()]:
        assert [n for n in kind.model_fields if "_" in n] == [], kind


def test_an_old_attribute_reads_with_a_warning():
    config = build(NEW)
    with pytest.warns(DeprecationWarning, match="time_column -> time"):
        assert config.data.time_column == "t"
    with pytest.warns(DeprecationWarning, match="horizon_rows -> horizon"):
        assert config.validation.horizon_rows == 5
    with pytest.warns(DeprecationWarning, match="false_positive_cost"):
        assert config.decision.false_positive_cost == 2.0
    with pytest.warns(DeprecationWarning, match="leakage_policy"):
        assert config.leakage_policy == "block"
    with pytest.warns(DeprecationWarning, match="config_hash -> digest"):
        assert config.config_hash() == config.digest()
    with pytest.warns(DeprecationWarning, match="primary_metric"):
        assert config.primary_metric == config.primary
    with pytest.raises(AttributeError):
        assert config.data.nothing is None


def test_a_forecast_in_the_old_spelling_hashes_the_same():
    old = {
        "uri": "d.csv",
        "target": "y",
        "time_column": "t",
        "horizon": 2,
        "seasonal_period": 7,
        "forecast_lags": [1],
        "forecast_calendar": ["month"],
    }
    new = {
        "uri": "d.csv",
        "target": "y",
        "time": "t",
        "horizon": 2,
        "period": 7,
        "lags": [1],
        "calendar": ["month"],
    }
    with pytest.warns(DeprecationWarning, match="old names"):
        before = tasks.Config(task="forecast", data=old)
    after = tasks.Config(task="forecast", data=new)
    assert before == after
    assert before.digest() == after.digest()
    assert after.data.value == "y"


FRAME = pandas.DataFrame(
    {"x": range(60), "t": range(60), "g": [0, 1, 2] * 20, "y": [0, 1] * 30}
)

PROJECT_OLD = {
    "time_budget": 120,
    "memory_limit_gb": 2.0,
    "time_column": "t",
    "time_as_feature": True,
    "excluded_columns": ["g"],
    "test_fraction": 0.3,
    "embargo_rows": 2,
    "leakage_policy": "block",
    "memory_budget_gb": None,
}

PROJECT_NEW = {
    "budget": 120,
    "limit": 2.0,
    "timestamp": "t",
    "temporal": True,
    "excluded": ["g"],
    "holdout": 0.3,
    "rows": 2,
    "leakage": "block",
    "memory": None,
}


def test_old_project_keywords_give_the_same_specification(tmp_path):
    with pytest.warns(DeprecationWarning, match="time_budget -> budget"):
        old = project.Project(FRAME, "y", output_dir=tmp_path, **PROJECT_OLD)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        new = project.Project(FRAME, "y", directory=tmp_path, **PROJECT_NEW)
    assert old.spec == new.spec
    assert old.spec.digest() == new.spec.digest()
    assert old.directory == new.directory
    with pytest.warns(DeprecationWarning, match="use Project.timestamp"):
        assert old.time_column == "t"


def test_every_old_project_keyword_names_a_keyword():
    fields = {f.name for f in project.dataclasses.fields(project.Definition)}
    assert set(keywords.FORMER.values()) <= fields
    assert not set(keywords.FORMER) & fields


def test_an_old_and_a_new_project_keyword_together_are_refused(tmp_path):
    with pytest.raises(errors.ConfigError, match="time_budget"):
        project.Project(
            FRAME, "y", directory=tmp_path, budget=60, time_budget=60
        )
