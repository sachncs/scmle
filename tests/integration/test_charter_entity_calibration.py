"""A charter with purpose new_entity calibrates per entity."""

import json
import pathlib

import numpy
import pandas
import pytest
import support

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts

KEY = "integration-key"


class TestCharterEntityCalibration:
    """The charter entity calibration tests."""

    @staticmethod
    def panel(entities=120, per=6, seed=0):
        rng = numpy.random.default_rng(seed)
        level = rng.normal(0, 1.5, entities)
        rows = []
        for entity in range(entities):
            x = rng.normal(size=per)
            y = 2 * x + level[entity] + rng.normal(0, 0.5, per)
            rows.append(
                pandas.DataFrame({"entity": f"e{entity}", "x": x, "y": y})
            )
        return pandas.concat(rows, ignore_index=True)

    @staticmethod
    def charter_file(tmp_path, **overrides):
        path = tmp_path / "charter.json"
        values = {"effect": 0.5, "quota": 3, **overrides}
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(**values), signing_key=KEY
        )
        return path

    @staticmethod
    def run(tmp_path, charter, **kwargs):
        return support.make_project(
            TestCharterEntityCalibration.panel(),
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=charter,
            **kwargs,
        ).run()

    @staticmethod
    def events(run_dir):
        lines = (
            (pathlib.Path(run_dir) / "events.jsonl").read_text().splitlines()
        )
        return [json.loads(line) for line in lines]

    def test_a_new_entity_charter_calibrates_on_one_score_per_entity(
        self, tmp_path
    ):
        path = self.charter_file(tmp_path, purpose=contracts.NEW_ENTITY)
        result = self.run(tmp_path, path, group="entity")
        found = [
            e
            for e in self.events(result.directory)
            if e["kind"] == "conformal.entity_wise"
        ]
        assert found
        entities = found[0]["data"]["entities"]
        assert 20 <= entities <= 120
        calibrator = result.bundle.conformal
        assert calibrator is not None and len(calibrator.scores) == entities
        assert result.bundle.plus is None

    def test_without_the_field_calibration_stays_row_wise(self, tmp_path):
        path = self.charter_file(tmp_path)
        result = self.run(tmp_path, path, group="entity")
        assert all(
            e["kind"] != "conformal.entity_wise"
            for e in self.events(result.directory)
        )
        assert len(result.bundle.conformal.scores) > 120

    def test_a_new_entity_charter_without_a_group_column_is_refused(
        self, tmp_path
    ):
        path = self.charter_file(tmp_path, purpose=contracts.NEW_ENTITY)
        with pytest.raises(errors.ConfigError, match=r"data\.group\b"):
            self.run(tmp_path, path)
