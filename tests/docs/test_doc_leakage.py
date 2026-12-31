"""Guarantees of docs/LEAKAGE.md that no other test enforced."""

import dataclasses
import inspect
import json

import numpy
import pandas
import pytest

from benchmarks.qualification import screen_certify
from scmle import cli
from scmle.api import project
from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
from scmle.contracts import tasks


class TestDocLeakage:
    """The doc leakage tests."""

    @staticmethod
    def table(rows=240, seed=0):
        """A binary table with one column that copies the target.

        Args:
            rows: Number of rows.
            seed: Seed of the random generator.

        Returns:
            A frame with four noise columns, the target `y` and its copy `leak`.
        """
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {f"x{i}": rng.normal(size=rows) for i in range(4)}
        )
        frame["y"] = (frame["x0"] + rng.normal(size=rows) > 0).astype(int)
        frame["leak"] = frame["y"] * 1.0
        return frame

    def test_every_entry_point_defaults_to_the_warn_policy(self):
        """Enforces docs/LEAKAGE.md:233.

        What `warn` does with a flagged column (it trains and labels the score)
        is enforced by tests/leakage/test_leakage.py, which runs it end to end.

        Also enforces website/src/learn/leakage.html:68-69.
        """
        fields = {
            field.name: field for field in dataclasses.fields(project.Project)
        }
        parser = cli.Registry.build()
        run = parser.parse_args(["run", "data.csv", "--target", "y"])

        assert fields["leakage"].default == "warn"
        assert tasks.Config.model_fields["leakage"].default == "warn"
        assert run.leakage == "warn"

    @pytest.mark.parametrize(
        "structure", [{"group_column": "g"}, {"time_column": "t"}]
    )
    def test_the_probe_screens_plants_with_the_real_screens_settings(
        self, monkeypatch, structure
    ):
        """Enforces docs/LEAKAGE.md:243.

        Also enforces website/src/learn/leakage.html:69-70.
        """
        calls = []
        original = scanner.Scanner.screen
        signature = inspect.signature(original)

        def recording(*args, **kwargs):
            calls.append(signature.bind(*args, **kwargs).arguments)
            return original(*args, **kwargs)

        # The digest traces package code, which the recording wrapper is not.
        digest = vetting.Vetting.fingerprint()
        monkeypatch.setattr(
            vetting.Vetting, "fingerprint", staticmethod(lambda: digest)
        )
        monkeypatch.setattr(scanner.Scanner, "screen", recording)
        frame = self.table(rows=200).assign(
            g=numpy.arange(200) % 20, t=numpy.arange(200)[::-1]
        )
        features = ["x0", "x1", "leak"]

        report = vetting.Vetting.certified("y", "classification", 3).vet(
            frame, features, time_budget_seconds=60.0, **structure
        )

        real, planted = calls
        assert list(planted["features"]) == [*features, *plants.DEFECTS]
        assert planted["self"].cfg == real["self"].cfg
        assert planted["block_size"] == real["block_size"]
        # One share of the budget covers both scans; `vet` applies it
        # before each one, so neither is handed a budget of its own.
        budget = "time_budget_seconds"
        assert planted.get(budget) is real.get(budget) is None
        if "group_column" in structure:
            assert planted["groups"].equals(real["groups"])
        else:
            assert real["block_size"] and planted["groups"] is None
        assert list(planted["frame"].index) == list(real["frame"].index)
        assert set(report.probe) == set(plants.KINDS)

    def test_an_attestation_that_expires_before_its_date_is_refused(
        self, tmp_path
    ):
        """Enforces docs/LEAKAGE.md:356.

        Also enforces website/src/learn/leakage.html:128.
        Also enforces website/src/learn/when-things-go-wrong.html:150.
        """
        record = {
            "column": "worst area",
            "attestor": "A. Pathologist",
            "role": "data owner",
            "statement": "available at prediction",
            "evidence": "imaging protocol v2",
            "date": "2026-11-05",
            "expires": "2026-11-04",
            "scope": "charter-hash",
            "seconds": 0,
        }
        path = tmp_path / "att.json"
        path.write_text(
            json.dumps({"schema_version": 2, "attestations": [record]}),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="expires must not precede date"):
            attestations.Affidavit.load(path)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "attestations": [{**record, "expires": "2026-11-05"}],
                }
            ),
            encoding="utf-8",
        )
        assert len(attestations.Affidavit.load(path)) == 1

    @pytest.mark.parametrize("kind", screen_certify.KINDS)
    def test_no_null_world_of_the_certification_was_flagged(self, kind):
        """Enforces docs/LEAKAGE.md:440 (0 of 1000 null worlds flagged).

        Also enforces website/src/learn/leakage.html:174.
        """
        document = json.loads(
            screen_certify.MEASUREMENTS_PATH.read_text(encoding="utf-8")
        )[kind]
        (cert,) = (
            planning.Certificates()
            .load()
            .current(settings.DETECTORS[kind], vetting.Vetting.fingerprint())
        )

        # The certificate counts false alarms over every world (null, grouped
        # and planted); the null worlds alone are the claim here.
        assert document["null_false_alarms"] == 0
        assert document["null_replicates"] == 1000
        for outcome in cert.outcomes:
            assert (
                outcome.certificate.alarms == document["suspect_false_alarms"]
            )
            assert outcome.certificate.clean == document["clean_worlds"]
