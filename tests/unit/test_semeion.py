"""A semeion-shaped table either yields a model or refuses at a named gate.

C14's refusal evidence recorded the OpenML table semeion (1,593 rows, 256
binary pixel columns, ten classes) ending, at a 30 s budget with four runs
at a time, in `ScmleError: all trials failed` (category internal) after
15 s. A loaded machine had left the first chunk a trial window of a second
or two: the chunk was allowed to start (more than `START_SECONDS` left),
and the hard time ceiling then killed every one of its trials. The
first-trial gate (`train.first_trial`) then refused only a chunk whose
every trial was skipped, so a chunk whose every trial was killed for want
of time ran on until selection found no successful trial. The gate now
also counts trials that failed because the window closed or the ceiling
killed them (`training.Training.starved`).

The table here has semeion's shape at a smaller size: binary columns, ten
balanced classes whose pixels are drawn from class prototypes.
"""

import numpy
import pandas
import pytest

from scmle.api import project
from scmle.contracts import errors
from scmle.runtime import limits

ROWS = 400
COLUMNS = 64
CLASSES = 10
# A pixel copies its class prototype with this probability and is noise
# otherwise: far enough from 0.5 that the classes are learnable, as
# semeion's handwritten digits are.
FIDELITY = 0.85
BUDGET = 30


class TestSemeion:
    """The semeion tests."""

    @staticmethod
    def table(seed: int = 0) -> pandas.DataFrame:
        """A semeion-shaped table: binary pixels and a ten-class label.

        Args:
            seed: Seed of the generator.

        Returns:
            `ROWS` rows of `COLUMNS` 0/1 integer columns `V1..` and a `Class`
            label 1-10, with the classes balanced.
        """
        generator = numpy.random.default_rng(seed)
        prototypes = generator.integers(0, 2, size=(CLASSES, COLUMNS))
        labels = numpy.arange(ROWS) % CLASSES
        generator.shuffle(labels)
        keep = generator.random((ROWS, COLUMNS)) < FIDELITY
        noise = generator.integers(0, 2, size=(ROWS, COLUMNS))
        pixels = numpy.where(keep, prototypes[labels], noise)
        frame = pandas.DataFrame(
            pixels, columns=[f"V{index + 1}" for index in range(COLUMNS)]
        )
        frame["Class"] = (labels + 1).astype(str)
        return frame

    @staticmethod
    def kill(supervisor, function, argument):
        """Stands in for `Supervisor.run` on a machine too loaded to finish.

        Raises:
            TrialError: Always, with the message the supervisor writes when
                the hard time ceiling kills a trial.
        """
        raise limits.TrialError(
            f"trial exceeded its {supervisor.ceiling:.1f}s "
            f"{limits.CEILING} and was killed"
        )

    def test_a_semeion_shaped_table_yields_a_model(self, tmp_path):
        result = project.Project(
            data=self.table(),
            target="Class",
            budget=BUDGET,
            directory=tmp_path,
            task="classification",
        ).run()
        assert result.model

    def test_a_first_chunk_killed_at_its_ceiling_refuses_at_the_gate(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(limits.Supervisor, "run", self.kill)
        with pytest.raises(errors.BlockedError) as raised:
            project.Project(
                data=self.table(),
                target="Class",
                budget=BUDGET,
                directory=tmp_path,
                task="classification",
            ).run()
        assert "left no time for a first trial" in str(raised.value)
        assert limits.CEILING in str(raised.value)
        assert raised.value.details["smallest_budget_seconds"] > 0
