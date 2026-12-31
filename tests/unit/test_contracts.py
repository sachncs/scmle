"""Tests for events, errors, plans and model-adapter contract."""

import json
from pathlib import Path

import pytest

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks


class TestContracts:
    """The contracts tests."""

    def test_event_log_writes_jsonl(self, tmp_path):
        log = events.Log(tmp_path / "events.jsonl")
        log.emit(
            events.Event(run_id="r1", kind="state.CREATED", reason="start")
        )
        log.emit(events.Event(run_id="r1", kind="state.VALIDATING"))
        lines = (tmp_path / "events.jsonl").read_text().splitlines()
        assert [json.loads(line)["kind"] for line in lines] == list(log.kinds())
        assert json.loads(lines[0])["reason"] == "start"

    def test_errors_carry_category_and_details(self):
        error = errors.SchemaError("bad", {"missing": ["a"]})
        assert isinstance(error, errors.DataError)
        assert error.category == "schema"
        assert error.details == {"missing": ["a"]}
        assert errors.BlockedError("x").details == {}

    def test_a_disclosed_error_gives_its_category_and_redacted_message(self):
        home = str(Path.home())
        error = errors.ArtifactError(f"missing {home}/bundle/model.joblib")
        assert errors.ArtifactError.disclosed
        assert errors.ScmleError.disclose(error) == (
            "artifact: missing ~/bundle/model.joblib"
        )

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (errors.InputError("value 7 in /private/data.csv"), "InputError"),
            (errors.KindError("wrong kind"), "KindError"),
            (errors.OrderError("not fitted"), "OrderError"),
            (ValueError("secret"), "ValueError"),
            (KeyboardInterrupt(), "KeyboardInterrupt"),
        ],
    )
    def test_an_undisclosed_error_gives_only_its_type_name(
        self, error, expected
    ):
        assert errors.ScmleError.disclose(error) == expected

    def test_feature_plan_helpers(self):
        plan = data.Blueprint(
            numeric=("a",), categorical=("b", "c"), dropped={"d": "constant"}
        )
        assert plan.features == ("a", "b", "c")
        assert plan.pick("categorical") == ("b", "c")
        assert plan.pick("datetime") == ()
        assert plan.encode()["dropped"] == {"d": "constant"}

    def test_plan_summary_and_dict(self):
        decision = experiments.Decision(
            technique="dummy",
            action=experiments.Edict.INCLUDE,
            reason="baseline",
        )
        plan = experiments.Plan(
            identifier="p1",
            task="regression",
            metric="rmse",
            validation="random",
            candidates=("dummy",),
            budget=60,
            decisions=(decision,),
        )
        assert "[include] dummy: baseline" in plan.summary()
        assert plan.encode()["decisions"][0]["action"] == "include"

    def test_trial_result_serializes_status(self):
        trial = experiments.Trial(
            "t1", "dummy", experiments.Termination.FAILED, error="boom"
        )
        assert trial.encode()["status"] == "failed"

    def test_adapter_rejection_reasons(self):
        class Probe(models.Model):
            name = "probe"
            family = "x"
            capabilities = models.Capabilities(
                tasks=frozenset({tasks.Task.BINARY}), scale=10
            )
            requires = ("definitely_not_installed_pkg",)

            def build(self, task, seed):
                raise NotImplementedError

        adapter = Probe()
        assert "does not support" in adapter.objection(tasks.Task.REGRESSION)
        assert "missing dependency" in adapter.objection(tasks.Task.BINARY)
        assert not adapter.available()

    def test_abstract_adapter_cannot_be_instantiated(self):
        # Enforces website/src/pages/docs/extensions.astro:134.
        with pytest.raises(TypeError):
            models.Model()
