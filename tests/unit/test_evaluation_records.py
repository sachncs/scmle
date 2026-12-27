"""Renamed evaluation and model records load their old versions unchanged.

Each fixture in `tests/fixtures/records/v1/evaluation` was written by the
code before the R6 renames: the conformal scores, the three estimation
envelopes and the modality curation at version 1. Loading one migrates it
to the current field names; the identity digests of the estimations are
anchored at version 1 and the HMAC signatures cover the layout a record was
stored in, so every pinned digest and signature still verifies. The
modality lifecycle's checkpoint and report are not read any more: the
lifecycle was deleted (plan item 1.J).
"""

import dataclasses
import json
import pathlib

import hypothesis
from hypothesis import strategies
import pytest

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import signing
from scmle.evaluation import conformal
from scmle.evaluation import envelope
from scmle.evaluation import longitudinal
from scmle.evaluation import parameter_estimation
from scmle.evaluation import sequential
from scmle.pipeline.kinds import dossier

OLD = pathlib.Path(__file__).parents[1] / "fixtures" / "records" / "v1"
OLD = OLD / "evaluation"
KEY = "fixture-key"
ESTIMATIONS = {
    "parameter": parameter_estimation.Estimation,
    "sequential": sequential.Estimation,
    "longitudinal": longitudinal.Estimation,
}


def stored(name):
    """The parsed old-version fixture."""
    return json.loads((OLD / f"{name}.json").read_text("utf-8"))


def test_old_conformal_scores_load_under_the_new_name():
    old = stored("conformal")
    calibrator = conformal.Calibrator.decode(old)
    assert calibrator.conditional == tuple(
        tuple(scores) for scores in old["class_scores"]
    )
    current = calibrator.encode()
    assert current[records.KEY] == 2
    assert "class_scores" not in current
    del current[records.KEY]
    restored = conformal.Calibrator.migrations[0].downgrade(current)
    assert restored == old


def test_a_conformal_record_newer_than_the_build_is_refused():
    newer = {**stored("conformal"), records.KEY: 3}
    with pytest.raises(errors.InputError, match="schema version"):
        conformal.Calibrator.decode(newer)


@hypothesis.given(
    scores=strategies.lists(
        strategies.floats(0.0, 1.0), min_size=20, max_size=40
    )
)
def test_a_conformal_record_survives_a_round_trip(scores):
    calibrator = conformal.Calibrator(
        "classification", tuple(scores), (0, 1), (tuple(scores), ())
    )
    layout = calibrator.encode()
    assert conformal.Calibrator.decode(layout) == calibrator
    del layout[records.KEY]
    step = conformal.Calibrator.migrations[0]
    assert step.upgrade(step.downgrade(layout)) == layout


@pytest.mark.parametrize("name", sorted(ESTIMATIONS))
def test_an_old_estimation_verifies_and_keeps_its_digest(name, tmp_path):
    kind = ESTIMATIONS[name]
    old = stored(name)
    assert old[records.KEY] == 1
    result = kind.read(OLD / f"{name}.json")
    assert result.digest() == old["digest"]
    layout = json.loads(json.dumps(result.encode()))
    assert records.History(kind.migrations).downgrade(layout) == old["report"]
    path = tmp_path / f"{name}.json"
    assert result.write(path) == old["digest"]
    current = json.loads(path.read_text("utf-8"))
    assert current[records.KEY] == envelope.VERSION
    assert current["digest"] == old["digest"]
    assert current["report"]["rows"] == dataclasses.asdict(result.rows)
    assert current["report"]["digests"] == {
        "frame": old["report"]["raw_input_fingerprint"]
    }
    assert kind.read(path) == result


@pytest.mark.parametrize("name", sorted(ESTIMATIONS))
def test_a_tampered_old_estimation_is_refused(name, tmp_path):
    old = stored(name)
    old["report"]["rows_used"] += 1
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        ESTIMATIONS[name].read(path)


def test_the_sequential_contrast_and_subjects_are_nested():
    old = stored("sequential")["report"]
    result = sequential.Estimation.decode(
        records.History(sequential.Estimation.migrations).upgrade(
            old, records.ORIGIN
        )
    )
    assert result.contrast.estimate == old["contrast_estimate"]
    assert result.contrast.se == old["contrast_standard_error"]
    assert list(result.contrast.interval) == old["contrast_interval"]
    assert dataclasses.asdict(result.subjects) == {
        "received": old["subjects_input"],
        "used": old["subjects_used"],
        "dropped": old["subjects_dropped"],
    }


@pytest.mark.parametrize("name", sorted(ESTIMATIONS))
@hypothesis.settings(max_examples=25)
@hypothesis.given(dropped=strategies.integers(0, 10_000))
def test_an_estimation_survives_a_round_trip(name, dropped):
    kind = ESTIMATIONS[name]
    base = kind.decode(
        records.History(kind.migrations).upgrade(
            stored(name)["report"], records.ORIGIN
        )
    )
    rows = envelope.Counts(base.rows.used + dropped, base.rows.used, dropped)
    result = dataclasses.replace(base, rows=rows)
    again = kind.decode(json.loads(json.dumps(result.encode())))
    assert again == result
    assert again.digest() == result.digest()
    layout = result.encode()
    older = records.History(kind.migrations).downgrade(layout)
    assert (
        records.History(kind.migrations).upgrade(older, records.ORIGIN)
        == layout
    )


def test_unfold_refuses_unknown_nested_keys():
    with pytest.raises(errors.InputError, match="unknown keys"):
        envelope.unfold(
            {"rows": {"spare": 1}}, {"rows": {"rows_input": "received"}}
        )


def test_an_old_curation_still_verifies_and_keeps_its_content_digest():
    old = stored("curation")
    curation = dossier.Curation.load(OLD / "curation.json", KEY)
    assert curation.version == 1
    assert curation.digests == {"dataset": old["dataset_hash"]}
    assert curation.samples == old["sample_count"]
    assert curation.card == old["dataset_card"]
    assert curation.encode() == old
    assert curation.digest == old["content_digest"]
    current = dataclasses.replace(curation, version=dossier.VERSIONS[-1])
    assert current.digest == old["content_digest"]
    assert "samples" in current.encode()


@hypothesis.settings(max_examples=25)
@hypothesis.given(
    samples=strategies.integers(0, 10_000),
    version=strategies.sampled_from(dossier.VERSIONS),
)
def test_a_curation_survives_a_round_trip(samples, version):
    base = dossier.Curation.decode(stored("curation"))
    draft = dataclasses.replace(
        base,
        samples=samples,
        curation={**base.curation, "sample_count": samples},
        card={**base.card, "sample_count": samples},
        version=version,
    )
    curation = dataclasses.replace(
        draft, signature=signing.Signer(key=KEY).mac(draft.preimage())
    )
    record = json.loads(json.dumps(curation.encode()))
    again = dossier.Curation.decode(record)
    assert again == curation
    assert again.verify(KEY)
