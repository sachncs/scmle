"""Pins for prediction-log behaviours the integration suite left unchecked.

A stub bundle stands in for a trained one, so each test names exactly what
the log is expected to write.
"""

import dataclasses
import hashlib
import json
import types

import numpy
import pandas
import pytest

import scmle.artifacts.bundle
from scmle.contracts import observability
from scmle.monitoring import events


class TestMonitoringEventsMutants:
    """The monitoring events mutants tests."""

    @staticmethod
    def make_policy(retention_days=30, redacted=("features",)):
        return observability.Requirements(
            retention=retention_days,
            signals=(observability.Indicator.LATENCY,),
            fields=redacted,
            thresholds={},
        )

    @staticmethod
    def make_bundle(task="binary_classification", fail=None, files=None):
        def prepare(data):
            if fail is not None:
                raise fail
            return data.copy()

        def predict(data):
            return numpy.arange(len(data)) % 2

        def predict_proba(data):
            return numpy.column_stack(
                [numpy.full(len(data), 0.25), numpy.full(len(data), 0.75)]
            )

        return types.SimpleNamespace(
            prepare=prepare,
            predict=predict,
            predict_proba=predict_proba,
            schema=types.SimpleNamespace(task=task),
            info=types.SimpleNamespace(
                version="v7",
                files={} if files is None else files,
            ),
        )

    @staticmethod
    def records(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_the_sidecar_sits_beside_the_log_with_its_own_suffix(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl")
        assert log.sidecar == tmp_path / "p.observability.jsonl"
        assert log.policy is None
        assert log.run is None

    def test_append_writes_one_typed_json_line(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl")
        log.append("note", {"when": pandas.Timestamp("2026-01-02"), "n": 3})
        log.append("note", {"n": 4})
        text = (tmp_path / "p.jsonl").read_text()
        assert text.endswith("\n")
        lines = text.splitlines()
        assert json.loads(lines[0]) == {
            "type": "note",
            "when": "2026-01-02 00:00:00",
            "n": 3,
        }
        assert lines[1] == '{"type": "note", "n": 4}'

    def test_predictions_are_logged_with_features_probability_and_version(
        self,
        tmp_path,
    ):
        log = events.Journal(tmp_path / "p.jsonl")
        data = pandas.DataFrame({"a": [1.5, None], "b": ["x", "y"]})
        logged = log.chronicle(self.make_bundle(), data, ["e1", "e2"])
        assert [e.event_id for e in logged] == ["e1", "e2"]
        assert [e.model_version for e in logged] == ["v7", "v7"]
        assert [e.prediction for e in logged] == [0, 1]
        assert [e.probability for e in logged] == [0.75, 0.75]
        assert logged[1].features == {"a": None, "b": "y"}
        assert logged[0].features == {"a": 1.5, "b": "x"}
        assert all(e.timestamp.endswith("+00:00") for e in logged)
        stored = self.records(tmp_path / "p.jsonl")
        assert [r["type"] for r in stored] == ["prediction", "prediction"]
        assert stored[0] == {
            "type": "prediction",
            **dataclasses.asdict(logged[0]),
        }
        assert not (tmp_path / "p.observability.jsonl").exists()

    def test_a_regression_bundle_logs_no_probability(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl")
        data = pandas.DataFrame({"a": [1.0, 2.0, 3.0]})
        logged = log.chronicle(self.make_bundle("regression"), data, None)
        assert [e.probability for e in logged] == [None, None, None]
        assert len({e.event_id for e in logged}) == 3
        assert all(len(e.event_id) == 32 for e in logged)

    def test_event_ids_must_match_the_rows(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl")
        data = pandas.DataFrame({"a": [1.0, 2.0]})
        with pytest.raises(
            ValueError, match="event_ids must have one id per input row"
        ):
            log.chronicle(self.make_bundle(), data, ["only-one"])
        with pytest.raises(ValueError, match="one id per input row"):
            log.chronicle(self.make_bundle(), data, ["a", "b", "c"])
        assert not (tmp_path / "p.jsonl").exists()

    def test_the_sidecar_carries_one_redacted_success_event_per_request(
        self, tmp_path
    ):
        log = events.Journal(
            tmp_path / "p.jsonl",
            policy=self.make_policy(redacted=("email", "features")),
            run="serve-9",
        )
        data = pandas.DataFrame({"a": [1.0, 2.0]})
        bundle = self.make_bundle(
            files={scmle.artifacts.bundle.MODEL_FILE: "model-digest"}
        )
        log.chronicle(bundle, data, ["x", "y"])
        sidecar = self.records(log.sidecar)
        assert [r["request"] for r in sidecar] == ["x", "y"]
        for record in sidecar:
            assert record["type"] == "inference"
            assert record["run"] == "serve-9"
            assert record["digests"]["model"] == "model-digest"
            assert record["outcome"] == "success"
            assert record["error"] is None
            assert record["redacted"] == ["email", "features"]
            assert record["latency"] >= 0.0
            assert record["timestamp"].endswith("+00:00")
        assert (
            sidecar[0]["digests"]["payload"] == sidecar[1]["digests"]["payload"]
        )
        expected = hashlib.sha256(
            pandas.util.hash_pandas_object(data, index=False)
            .to_numpy(dtype="uint64")
            .tobytes()
        ).hexdigest()
        assert sidecar[0]["digests"]["payload"] == expected
        assert log.sidecar.read_text().count("\n") == 2
        assert ", " not in log.sidecar.read_text().splitlines()[0]

    def test_the_run_id_and_model_fingerprint_fall_back_to_the_model_version(
        self,
        tmp_path,
    ):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        log.chronicle(
            self.make_bundle(), pandas.DataFrame({"a": [1.0]}), ["only"]
        )
        (record,) = self.records(log.sidecar)
        assert record["run"] == "v7"
        assert record["digests"]["model"] == "v7"

    @pytest.mark.parametrize("failure", [TypeError, ValueError])
    def test_unhashable_cells_fall_back_to_a_json_fingerprint(
        self, tmp_path, monkeypatch, failure
    ):
        def refuse(*args, **kwargs):
            raise failure("unhashable")

        monkeypatch.setattr(pandas.util, "hash_pandas_object", refuse)
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        data = pandas.DataFrame({"a": [1.5, 2.5]})
        log.chronicle(self.make_bundle(), data, ["u", "v"])
        (first, second) = self.records(log.sidecar)
        payload = data.to_json(
            orient="split", date_format="iso", default_handler=str
        ).encode("utf-8")
        assert second["digests"]["payload"] == first["digests"]["payload"]
        # The prefix marks the fallback so it never equals a pandas-hash print.
        expected = "json:" + hashlib.sha256(payload).hexdigest()
        assert first["digests"]["payload"] == expected

    def test_a_failure_is_logged_as_an_error_event_and_propagates(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        data = pandas.DataFrame({"a": [1.0, 2.0]})
        with pytest.raises(KeyError):
            log.chronicle(
                self.make_bundle(fail=KeyError("boom")),
                data,
                ["first", "second"],
            )
        (record,) = self.records(log.sidecar)
        assert record["request"] == "first"
        assert record["outcome"] == "error"
        assert record["error"] == "KeyError"
        assert record["digests"]["payload"] is None
        assert not (tmp_path / "p.jsonl").exists()

    def test_a_failure_without_event_ids_still_gets_a_request_id(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        with pytest.raises(ValueError, match="bad"):
            log.chronicle(
                self.make_bundle(fail=ValueError("bad")),
                pandas.DataFrame({"a": [1.0]}),
            )
        (record,) = self.records(log.sidecar)
        assert len(record["request"]) == 32
        assert record["error"] == "ValueError"
        empty = events.Journal(tmp_path / "q.jsonl", policy=self.make_policy())
        with pytest.raises(ValueError, match="bad"):
            empty.chronicle(
                self.make_bundle(fail=ValueError("bad")),
                pandas.DataFrame({"a": []}),
            )
        (record,) = self.records(empty.sidecar)
        assert len(record["request"]) == 32

    def test_log_observability_does_nothing_without_a_policy(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl")
        log.log(self.make_bundle(), "r", 0.0, "success", digest=None)
        assert not log.sidecar.exists()

    def test_the_error_category_and_latency_are_recorded(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        log.log(
            self.make_bundle(),
            "r1",
            0.0,
            "error",
            digest="fp",
            category="OSError",
        )
        (record,) = self.records(log.sidecar)
        assert record["error"] == "OSError"
        assert record["digests"]["payload"] == "fp"
        assert record["latency"] > 0.0

    @staticmethod
    def sidecar_line(timestamp):
        return json.dumps({"type": "inference", "timestamp": timestamp}) + "\n"

    def test_retention_reports_the_window_and_keeps_the_boundary_event(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy(2))
        kept = self.sidecar_line("2026-10-18T10:00:00+00:00")
        log.sidecar.write_text(
            self.sidecar_line("2026-10-18T09:59:59+00:00")
            + kept
            + self.sidecar_line("2026-10-20T10:00:00+00:00"),
            encoding="utf-8",
        )
        result = log.purge("2026-10-20T10:00:00+00:00")
        assert result == {
            "observed_at": "2026-10-20T10:00:00+00:00",
            "cutoff": "2026-10-18T10:00:00+00:00",
            "retained": 2,
            "removed": 1,
        }
        assert log.sidecar.read_text(encoding="utf-8").startswith(kept)
        leftovers = [p.name for p in tmp_path.iterdir()]
        assert sorted(leftovers) == ["p.observability.jsonl"]

    def test_retention_without_a_sidecar_reports_zero_counts(self, tmp_path):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy(1))
        assert log.purge("2026-10-20T10:00:00+00:00") == {
            "observed_at": "2026-10-20T10:00:00+00:00",
            "cutoff": "2026-10-19T10:00:00+00:00",
            "retained": 0,
            "removed": 0,
        }
        now = log.purge()
        assert now["observed_at"].endswith("+00:00")

    def test_retention_demands_a_policy_and_a_valid_time(self, tmp_path):
        bare = events.Journal(tmp_path / "p.jsonl")
        with pytest.raises(
            ValueError, match="retention enforcement requires an observability"
        ):
            bare.purge("2026-10-20T10:00:00+00:00")
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy())
        with pytest.raises(ValueError, match="observed_at"):
            log.purge("not-a-time")

    def test_retention_keeps_every_event_when_the_policy_is_not_expired(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl", policy=self.make_policy(30))
        original = self.sidecar_line("2026-10-19T10:00:00+00:00") * 2
        log.sidecar.write_text(original, encoding="utf-8")
        result = log.purge("2026-10-20T10:00:00+00:00")
        assert (result["retained"], result["removed"]) == (2, 0)
        assert log.sidecar.read_text(encoding="utf-8") == original

    def test_inference_timestamp_accepts_only_inference_objects(self):
        parsed = events.Journal.moment(
            '{"type":"inference","timestamp":"2026-10-18T10:00:00+00:00"}'
        )
        assert parsed.isoformat() == "2026-10-18T10:00:00+00:00"
        with pytest.raises(ValueError, match="must be JSON objects"):
            events.Journal.moment("[1]")
        with pytest.raises(ValueError, match="must have type inference"):
            events.Journal.moment('{"type":"error","timestamp":"x"}')
        with pytest.raises(ValueError, match="must have type inference"):
            events.Journal.moment('{"timestamp":"2026-10-18T10:00:00+00:00"}')
        with pytest.raises(ValueError, match=r"event\.timestamp"):
            events.Journal.moment('{"type":"inference","timestamp":"nope"}')

    def test_outcomes_are_logged_in_order_and_joined_by_event_id(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl")
        data = pandas.DataFrame({"a": [1.0, 2.0, 3.0]})
        log.chronicle(self.make_bundle(), data, ["a", "b", "c"])
        logged = log.record({"c": numpy.int64(1), "a": 0})
        assert [e.event_id for e in logged] == ["c", "a"]
        assert [e.actual for e in logged] == [1, 0]
        assert type(logged[0].actual) is int
        assert logged[0].timestamp.endswith("+00:00")
        stored = self.records(tmp_path / "p.jsonl")
        assert [r["type"] for r in stored][-2:] == ["outcome", "outcome"]
        features, predicted, actual = log.load()
        assert list(features.index) == ["a", "b", "c"]
        assert list(features.columns) == ["a"]
        assert predicted.tolist() == [0, 1, 0]
        assert actual["a"] == 0 and actual["c"] == 1
        assert numpy.isnan(actual["b"])

    def test_a_later_record_replaces_an_earlier_one_for_the_same_event(
        self, tmp_path
    ):
        log = events.Journal(tmp_path / "p.jsonl")
        log.record({"a": 0})
        log.record({"a": 1})
        log.append(
            "prediction",
            {"event_id": "a", "features": {"f": 1}, "prediction": "old"},
        )
        log.append(
            "prediction",
            {"event_id": "a", "features": {"f": 2}, "prediction": "new"},
        )
        features, predicted, actual = log.load()
        assert features["f"].tolist() == [2]
        assert predicted.tolist() == ["new"]
        assert actual.tolist() == [1]

    def test_to_plain_unwraps_numpy_scalars_only(self):
        assert type(events.Journal.unwrap(numpy.float64(1.5))) is float
        assert events.Journal.unwrap("text") == "text"
        assert events.Journal.unwrap(None) is None
