"""A real Project run as a job: durable workdir, restore and resume."""

import json
import pathlib
import tempfile
import threading

import numpy
import pandas

from scmle.contracts import errors
from scmle.runners import base
from scmle.runners import local
from scmle.runners import project
from scmle.runtime import retry
from scmle.storage import objectstore
from tests import budget

# The budget the job states; a loaded machine may need the larger one an
# honest refusal names (`tests.budget.attempt`).
BUDGET_SECONDS = 20
OPTIONS = {
    "search": {"leaders": 0},
    "models": {"exclude": {"families": ["boosting", "deep_learning"]}},
}


class TestRunnerProject:
    """The runner project tests."""

    @staticmethod
    def make_frame():
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=200), "b": rng.normal(size=200)}
        )
        noise = rng.normal(scale=0.5, size=200)
        frame["y"] = ((frame.a + 0.5 * frame.b + noise) > 0).astype(int)
        return frame

    def test_workdir_sync_pushes_changes_and_restores(self, tmp_path):
        store = objectstore.Disk(tmp_path / "store")
        source = tmp_path / "work"
        (source / "sub").mkdir(parents=True)
        (source / "a.txt").write_text("one")
        (source / "sub" / "b.txt").write_text("two")
        sync = project.Mirror(store, "runs/x/workdir/", source)
        assert sync.push() == 2 and sync.push() == 0
        (source / "a.txt").write_text("changed")
        assert sync.push() == 1
        target = tmp_path / "restored"
        target.mkdir()
        other = project.Mirror(store, "runs/x/workdir/", target)
        assert other.restore() == 2
        assert (target / "a.txt").read_text() == "changed"
        assert (target / "sub" / "b.txt").read_text() == "two"
        assert project.Workload.locate(target) is None

    @staticmethod
    def spec_of(seconds, run_id="churn-1"):
        return base.Job(
            identifier=run_id,
            name="churn",
            project={
                "data": "data/train.csv",
                "target": "y",
                "options": {**OPTIONS, "budget": seconds},
            },
            identity="arn:train",
            retries=retry.Retries(
                attempts=3,
                base_delay_seconds=0.1,
                factor=1.0,
                max_delay_seconds=1.0,
            ),
        )

    @staticmethod
    def runner_for(store, workload):
        return local.Runner(store, workload, identity="arn:serve", interval=0)

    @staticmethod
    def submit(root, seconds, workload=project.project):
        """Runs the project job with a budget in a fresh store under `root`.

        Returns:
            The store and the job's manifest.
        """
        store = objectstore.Disk(root / f"store-{seconds}")
        store.put(
            "data/train.csv",
            TestRunnerProject.make_frame().to_csv(index=False).encode(),
        )
        return store, TestRunnerProject.runner_for(store, workload).run(
            TestRunnerProject.spec_of(seconds)
        )

    @staticmethod
    def refusal(outcome):
        """What a failed job reports, read for a budget refusal, or None.

        A job's reason keeps only the error's text, so an "all trials failed"
        is rebuilt with the trial errors the job's mirrored workdir recorded,
        for `tests.budget.closed` to read.
        """
        store, manifest = outcome[0], outcome[1]
        if manifest.state == "succeeded" or not manifest.attempts:
            return None
        reason = manifest.attempts[-1].reason
        if not reason.endswith(budget.EXHAUSTED):
            return reason
        trials = [
            json.loads(store.get(m.key)[0])
            for m in store.catalog("runs/churn-1/workdir/")
            if "/trials/trial_" in m.key and m.key.endswith(".json")
        ]
        return errors.ScmleError(
            budget.EXHAUSTED, {"errors": [t.get("error") for t in trials]}
        )

    def test_a_project_runs_as_a_job(self, tmp_path):
        (store, manifest), ignored = budget.Budget.attempt(
            lambda seconds: self.submit(tmp_path, seconds),
            BUDGET_SECONDS,
            self.refusal,
        )
        assert manifest.state == "succeeded", manifest.attempts[-1].reason
        result = json.loads(store.get("runs/churn-1/result.json")[0])
        assert result["resumed"] is False and result["selected_model"]
        assert any(
            m.key.endswith(".json")
            for m in store.catalog("runs/churn-1/workdir/")
        )
        assert not pathlib.Path(
            tempfile.gettempdir(), "scmle-job-churn-1"
        ).exists()

    def test_a_cancelled_project_is_interrupted_and_the_retry_resumes_it(
        self, tmp_path
    ):
        def cancelled(seconds):
            attempts = []

            def cancel_first_attempt(started):
                attempts.append(started)
                if len(attempts) == 1:
                    threading.Timer(3.0, started.cancel).start()

            workload = project.Workload(interval=1.0, hook=cancel_first_attempt)
            store, manifest = self.submit(tmp_path, seconds, workload)
            return store, manifest, attempts

        (store, manifest, attempts), ignored = budget.Budget.attempt(
            cancelled, BUDGET_SECONDS, self.refusal
        )
        assert manifest.state == "succeeded", manifest.attempts
        assert [a.state for a in manifest.attempts] == [
            "interrupted",
            "succeeded",
        ]
        result = json.loads(store.get("runs/churn-1/result.json")[0])
        assert result["resumed"] is True and result["selected_model"]
        assert len(attempts) == 1
