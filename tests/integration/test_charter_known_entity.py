"""A charter with purpose known_entity_future does not make an
entity the unit: its rows sit on both sides, the final test rows come last."""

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

KEY = "known-entity-key"


class TestCharterKnownEntity:
    """The charter known entity tests."""

    @staticmethod
    def panel(entities=60, per=30, seed=0):
        rng = numpy.random.default_rng(seed)
        level = rng.normal(0, 1.5, entities)
        rows = []
        for entity in range(entities):
            x = rng.normal(size=per)
            y = 2 * x + level[entity] + rng.normal(0, 0.5, per)
            rows.append(
                pandas.DataFrame(
                    {
                        "entity": f"e{entity}",
                        "t": numpy.arange(per),
                        "x": x,
                        "y": y,
                    }
                )
            )
        return pandas.concat(rows, ignore_index=True)

    @staticmethod
    def charter_file(tmp_path, **overrides):
        path = tmp_path / "charter.json"
        values = {
            "effect": 0.5,
            "quota": 3,
            "purpose": contracts.KNOWN_ENTITY_FUTURE,
            **overrides,
        }
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(**values), signing_key=KEY
        )
        return path

    @staticmethod
    def run(tmp_path, charter, **kwargs):
        kwargs.setdefault("group", "entity")
        kwargs.setdefault("timestamp", "t")
        return support.make_project(
            TestCharterKnownEntity.panel(),
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=charter,
            **kwargs,
        ).run()

    @staticmethod
    def read(result, name):
        return json.loads((pathlib.Path(result.directory) / name).read_text())

    def test_entities_are_on_both_sides_and_the_final_rows_come_last(
        self, tmp_path
    ):
        result = self.run(tmp_path, self.charter_file(tmp_path))

        manifest = self.read(result, "split_manifest.json")
        frame = self.panel()
        explore = frame.iloc[manifest["sets"]["exploration"]]
        confirm = frame.iloc[manifest["sets"]["confirmation"]]
        assert len(confirm) > 0
        shared = set(explore.entity) & set(confirm.entity)
        assert len(shared) > 0.5 * confirm.entity.nunique()
        validation = self.read(result, "validation_manifest.json")
        final = frame.iloc[validation["test"]]
        development = frame.iloc[validation["training"]]
        assert final.t.min() >= development.t.quantile(0.5)
        assert set(final.entity) <= set(development.entity)
        events = (pathlib.Path(result.directory) / "events.jsonl").read_text()
        assert "unit.known_entity_future" in events

    def test_without_the_field_whole_entities_are_the_units(self, tmp_path):
        path = self.charter_file(tmp_path, purpose=None)
        result = self.run(tmp_path, path)
        manifest = self.read(result, "split_manifest.json")
        frame = self.panel()
        explore = frame.iloc[manifest["sets"]["exploration"]]
        confirm = frame.iloc[manifest["sets"]["confirmation"]]
        assert (
            not (set(explore.entity) & set(confirm.entity)) or len(confirm) == 0
        )

    def test_a_known_entity_charter_needs_the_entity_and_time_columns(
        self, tmp_path
    ):
        # Enforces website/src/pages/docs/qualification.astro:74.
        path = self.charter_file(tmp_path)
        with pytest.raises(errors.ConfigError, match=r"data\.time\b"):
            self.run(tmp_path, path, timestamp=None)
        with pytest.raises(errors.ConfigError, match=r"data\.group\b"):
            self.run(tmp_path, path, group=None)

    def test_a_known_entity_charter_refuses_an_entity_disjoint_validation(
        self, tmp_path
    ):
        # Enforces website/src/pages/docs/qualification.astro:74.
        path = self.charter_file(tmp_path)
        with pytest.raises(errors.ConfigError, match="time-ordered"):
            self.run(tmp_path, path, validation="group")

    def test_the_metric_interval_resamples_whole_entities(self, tmp_path):
        result = self.run(tmp_path, self.charter_file(tmp_path))

        uncertainty = self.read(result, "diagnostics/metric_uncertainty.json")
        assert uncertainty["resampling_unit"] == "groups"
        assert uncertainty["independent_units"] < uncertainty["evaluation_rows"]
