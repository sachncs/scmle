"""The parameter-estimation declaration, its checks and its records."""

import hashlib
import json
import types

import pandas
import pytest

from scmle.api import estimation
from scmle.contracts import errors
from scmle.evaluation import parameter_estimation


def estimand(features=("x", "t")):
    return parameter_estimation.Estimand(
        name="beta",
        outcome="y",
        population="all rows",
        likelihood="gaussian",
        features=features,
        assumptions=("iid",),
    )


def policy(**fields):
    return parameter_estimation.Config(**{"estimator": "linear", **fields})


def ate(estimator, **fields):
    return policy(
        estimator=estimator,
        covariance="iid",
        treatment=1,
        causal_assumptions=(
            "consistency",
            "conditional_exchangeability",
            "positivity",
        ),
        **fields,
    )


def test_the_declaration_needs_both_or_neither():
    assert estimation.Declaration().encode() == {
        "schema_version": 2,
        "enabled": False,
    }
    declared = estimation.Declaration(
        estimand=estimand(), policy=policy()
    ).encode()
    assert declared["enabled"] is True
    assert declared["estimand"] == estimand().encode()
    assert declared["policy"] == policy().encode()
    for half in ({"estimand": estimand()}, {"policy": policy()}):
        with pytest.raises(errors.ConfigError, match="requires both"):
            estimation.Declaration(**half)


def test_the_fingerprint_is_of_compact_sorted_json():
    record = {"b": 1, "a": [1, 2]}
    assert (
        estimation.Envelope.fingerprint(record)
        == hashlib.sha256(b'{"a":[1,2],"b":1}').hexdigest()
    )


def store(tmp_path, envelope, lock=None):
    digest = estimation.Envelope.fingerprint(envelope)
    body = {**envelope, "digest": digest}
    (
        tmp_path / estimation.PARAMETER_ESTIMATION_DECLARATION_ARTIFACT
    ).write_text(json.dumps(body), encoding="utf-8")
    (tmp_path / estimation.PARAMETER_ESTIMATION_DECLARATION_LOCK).write_text(
        (lock or digest) + "\n", encoding="utf-8"
    )
    return tmp_path


def disabled(config="c"):
    return {
        "schema_version": 2,
        "enabled": False,
        "project_config_hash": config,
    }


def test_unwrap_returns_the_declaration_without_its_digest(tmp_path):
    found = estimation.Envelope.unwrap(store(tmp_path, disabled()), "c")
    assert found.record == disabled()
    assert found.directory == tmp_path


def test_unwrap_refuses_every_kind_of_damage(tmp_path):
    with pytest.raises(errors.ArtifactError, match="missing or unreadable"):
        estimation.Envelope.unwrap(tmp_path, "c")
    store(tmp_path, disabled(), lock="0")
    with pytest.raises(errors.ArtifactError, match="digest mismatch"):
        estimation.Envelope.unwrap(tmp_path, "c")
    store(tmp_path, disabled())
    with pytest.raises(errors.ArtifactError, match="does not match the run"):
        estimation.Envelope.unwrap(tmp_path, "other")
    store(tmp_path, {**disabled(), "schema_version": 3})
    with pytest.raises(errors.ArtifactError, match="unsupported"):
        estimation.Envelope.unwrap(tmp_path, "c")
    store(tmp_path, {**disabled(), "schema_version": 0})
    with pytest.raises(errors.ArtifactError, match="unsupported"):
        estimation.Envelope.unwrap(tmp_path, "c")
    path = tmp_path / estimation.PARAMETER_ESTIMATION_DECLARATION_ARTIFACT
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(errors.ArtifactError, match="must be a JSON object"):
        estimation.Envelope.unwrap(tmp_path, "c")
    path.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(
        errors.ArtifactError, match="digest is missing"
    ) as caught:
        estimation.Envelope.unwrap(tmp_path, "c")
    assert caught.value.details == {"run_dir": str(tmp_path)}


def test_unwrap_refuses_a_version_one_declaration(tmp_path):
    store(tmp_path, {**disabled(), "schema_version": 1})
    with pytest.raises(
        errors.ArtifactError,
        match="unsupported parameter estimation declaration schema",
    ):
        estimation.Envelope.unwrap(tmp_path, "c")


def test_restore_returns_nothing_for_a_disabled_run(tmp_path):
    restored = estimation.Envelope.unwrap(
        store(tmp_path, disabled()), "c"
    ).restore()
    assert restored == estimation.Declaration()
    store(tmp_path, {**disabled(), "estimand": {}})
    with pytest.raises(errors.ArtifactError, match="has extra fields"):
        estimation.Envelope.unwrap(tmp_path, "c").restore()


def enabled(**changes):
    declared = estimation.Declaration(
        estimand=estimand(), policy=policy()
    ).encode()
    return {**declared, "project_config_hash": "c", **changes}


def test_restore_rebuilds_an_enabled_declaration(tmp_path):
    found = estimation.Envelope.unwrap(store(tmp_path, enabled()), "c")
    assert found.restore() == estimation.Declaration(
        estimand=estimand(), policy=policy()
    )


def test_restore_refuses_an_incomplete_or_invalid_declaration(tmp_path):
    incomplete = enabled()
    del incomplete["policy"]
    store(tmp_path, incomplete)
    with pytest.raises(errors.ArtifactError, match="incomplete"):
        estimation.Envelope.unwrap(tmp_path, "c").restore()
    store(tmp_path, enabled(enabled="yes"))
    with pytest.raises(errors.ArtifactError, match="incomplete"):
        estimation.Envelope.unwrap(tmp_path, "c").restore()
    store(tmp_path, enabled(estimand={"name": "only"}))
    with pytest.raises(errors.ArtifactError, match="is invalid"):
        estimation.Envelope.unwrap(tmp_path, "c").restore()


def test_rebuild_restores_tuples_and_the_prior():
    prior = parameter_estimation.Prior(
        mean=(0.0, 0.0), precision=((1.0, 0.0), (0.0, 1.0))
    )
    chosen = policy(
        estimator="bayesian_linear",
        covariance="iid",
        prior=prior,
    )
    declared = json.loads(
        json.dumps(
            estimation.Declaration(estimand=estimand(), policy=chosen).encode()
        )
    )
    rebuilt = estimation.Declaration.rebuild(declared)
    rebuilt_estimand, rebuilt_policy = rebuilt.estimand, rebuilt.policy
    assert rebuilt_estimand == estimand()
    assert rebuilt_policy == chosen
    causal = ate("ipw_ate")
    declared = json.loads(
        json.dumps(
            estimation.Declaration(estimand=estimand(), policy=causal).encode()
        )
    )
    assert estimation.Declaration.rebuild(declared).policy == causal
    assert rebuilt_policy.prior.precision == ((1.0, 0.0), (0.0, 1.0))


def test_load_reads_a_declaration_file(tmp_path):
    path = tmp_path / "d.json"
    expected = estimation.Declaration(estimand=estimand(), policy=policy())
    path.write_text(json.dumps(expected.encode()))
    assert estimation.Declaration.load(path) == expected
    stripped = expected.encode()
    del stripped["schema_version"]
    path.write_text(json.dumps(stripped))
    assert estimation.Declaration.load(path) == expected


def test_load_refuses_unreadable_or_foreign_files(tmp_path):
    path = tmp_path / "d.json"
    with pytest.raises(errors.ConfigError, match="cannot be read") as caught:
        estimation.Declaration.load(path)
    assert caught.value.details == {"path": str(path)}
    path.write_text('{"estimand": {}}')
    with pytest.raises(errors.ConfigError, match="with `estimand` and"):
        estimation.Declaration.load(path)
    path.write_text('{"estimand": {}, "policy": {}, "schema_version": 9}')
    with pytest.raises(errors.ConfigError, match="unsupported"):
        estimation.Declaration.load(path)
    path.write_text('{"estimand": {}, "policy": {}}')
    with pytest.raises(errors.ConfigError, match="is invalid"):
        estimation.Declaration.load(path)


def test_refuse_records_the_reason_and_removes_an_old_report(tmp_path):
    (tmp_path / estimation.REPORT).write_text("{}")
    error = errors.DataError("too few rows", {"rows": 3})
    declared = estimation.Declaration(estimand=estimand(), policy=policy())
    path = declared.refuse(tmp_path / "out", error)
    assert path == tmp_path / "out" / estimation.REFUSAL
    record = json.loads(path.read_text("utf-8"))
    assert record == {
        "schema_version": 1,
        "status": "refused",
        "reason": "too few rows",
        "category": error.category,
        "details": {"rows": 3},
        "estimand": json.loads(json.dumps(estimand().encode())),
        "policy": json.loads(json.dumps(policy().encode())),
    }
    (tmp_path / "out" / estimation.REPORT).write_text("{}")
    declared.refuse(tmp_path / "out", error)
    assert not (tmp_path / "out" / estimation.REPORT).exists()


def orchestrator(treatment=None):
    return types.SimpleNamespace(
        spec=types.SimpleNamespace(
            data=types.SimpleNamespace(treatment=treatment)
        )
    )


def test_locate_checks_the_treatment_column():
    chosen = ate("ipw_ate")
    with pytest.raises(
        errors.ConfigError, match="ipw_ate parameter estimation"
    ):
        estimation.Track(
            orchestrator=orchestrator(), estimand=estimand(), policy=chosen
        ).locate()
    with pytest.raises(errors.ConfigError, match="included in estimand"):
        estimation.Track(
            orchestrator=orchestrator("z"), estimand=estimand(), policy=chosen
        ).locate()
    with pytest.raises(errors.ConfigError, match="treatment_position must"):
        estimation.Track(
            orchestrator=orchestrator("t"),
            estimand=estimand(("t", "x")),
            policy=chosen,
        ).locate()
    assert (
        estimation.Track(
            orchestrator=orchestrator("t"), estimand=estimand(), policy=chosen
        ).locate()
        == "t"
    )


def test_screen_lists_the_declared_columns_and_their_gaps():
    frame = pandas.DataFrame(
        {"x": [1.0, None], "t": [0, 1], "y": [1.0, 2.0], "g": ["a", "b"]}
    )
    complete = policy(missing="complete_case", cluster="g")
    assert estimation.Track(
        orchestrator=orchestrator(), estimand=estimand(), policy=complete
    ).screen(frame) == (
        ["x", "t", "y", "g"],
        None,
        {"x": 1},
    )
    with pytest.raises(errors.DataError, match="complete_case policy"):
        estimation.Track(
            orchestrator=orchestrator(), estimand=estimand(), policy=policy()
        ).screen(frame)
    with pytest.raises(errors.DataError, match=r"missing: \['z'\]"):
        estimation.Track(
            orchestrator=orchestrator(),
            estimand=estimand(("x", "z")),
            policy=complete,
        ).screen(frame)
    doubly = ate("aipw_ate", missing="complete_case")
    assert estimation.Track(
        orchestrator=orchestrator("t"), estimand=estimand(), policy=doubly
    ).screen(frame)[1] == ("t")


def test_trace_names_the_source_only_for_real_data(tmp_path):
    frame = pandas.DataFrame({"a": [1]})
    found = estimation.Track.trace("<memory>", frame)
    assert found["source_uri"] == "<memory>"
    assert found["source_identity"] is None
    assert found["snapshot_id"]
    assert (
        estimation.Track.trace("<in-memory>", frame)["source_identity"] is None
    )


def test_estimate_is_tabular_only():
    other = types.SimpleNamespace(
        spec=types.SimpleNamespace(data=types.SimpleNamespace(modality="image"))
    )
    with pytest.raises(errors.ConfigError, match="tabular modality"):
        estimation.Track(
            orchestrator=other, estimand=estimand(), policy=policy()
        ).estimate()
