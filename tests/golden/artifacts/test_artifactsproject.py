"""Golden outputs of the project lifecycle on one small, clock-free run.

The session fixture `trained` (conftest.py) runs one project whose only
candidates are logistic regression and the dummy baseline. These goldens
pin `scmle.api.project`, `scmle.api.predict`, `scmle.artifacts.results.Run`,
`scmle.artifacts.report` and `scmle.artifacts.reproducibility.reread`.
"""

import warnings

import pandas

from scmle.api import keywords
import scmle.api.predict
import scmle.api.project
from scmle.artifacts import report
from scmle.artifacts import reproducibility
from tests import support

# Fields stamped with the wall clock or measured in seconds.
CLOCK = (
    "elapsed",
    "elapsed_seconds",
    "seconds",
    "duration",
    "started",
    "finished",
    "timestamp",
    "created",
    "time",
    "fit_seconds",
    "fit_time",
    "predict_seconds",
    "score_time",
    "wall",
    "cpu",
    "memory",
    "peak",
    "rss",
    "at",
    "opened",
    "closed",
    "environment",
    "python",
    "platform",
    "commit",
    "tree",
    "libraries",
    "threads",
    "blas",
    "sklearn",
    "pandas",
    "scmle",
    "latency",
    # Digests of content that names the run's own temporary directory.
    "snapshot",
    "snapshot_id",
    "config_hash",
    "configuration",
    "manifest_sha256",
    "digests",
    "version",
)
# Facts of the installed environment rather than of the run: the host and
# Python release, and the SBOM's package list with the serial number derived
# from it.
HOST = ("machine", "components", "serialNumber")


class TestProject:
    def test_definition(self, golden, trained):
        definition = scmle.api.project.Definition(
            trained.frame, "y", identifiers=["id"], seed=0
        )
        golden.check(
            "projectdefinition",
            {
                "describe": scmle.api.project.describe(
                    definition, trained.frame
                ),
                "configure": scmle.api.project.configure(
                    definition, trained.frame
                ),
                "plan": trained.plan,
                "recommendations": trained.project.recommendations(),
            },
            masked=(*CLOCK, "identifier"),
        )

    def test_run(self, golden, trained):
        run = trained.run
        rows = trained.frame.drop(columns="y").head(6)
        golden.check(
            "projectrun",
            {
                "identifier": run.identifier,
                "state": run.state,
                "model": run.model,
                "accomplished": run.accomplished,
                "summary": run.summary(),
                "tally": run.tally(),
                "suspect": run.suspect(),
                "leaderboard": run.leaderboard().drop(
                    columns=[
                        c
                        for c in run.leaderboard().columns
                        if "time" in c or "second" in c
                    ]
                ),
                "trials": [trial.identifier for trial in run.trials],
                "diagnose": run.diagnose(run.trials[0]),
                "salience": run.salience(),
                "predict": run.predict(rows),
                "proba": run.predict_proba(rows),
                "explain": run.explain(
                    rows.head(2), trained.frame.drop(columns="y").head(30)
                ),
                "evaluation": run.evaluation,
                "files": sorted(p.name for p in run.directory.iterdir()),
                "saved": sorted(p.name for p in trained.saved.iterdir()),
            },
            masked=(*CLOCK, *HOST),
        )

    def test_report(self, golden, trained):
        renderer = report.Renderer()
        html = renderer.render(trained.run, trained.run.leaderboard())
        golden.check(
            "projectreport",
            {
                "length": len(html) > 1000,
                "headings": [
                    line.strip()
                    for line in html.splitlines()
                    if line.strip().startswith(("<h1", "<h2"))
                ],
                "reliability": report.Renderer.reliability(trained.run),
            },
        )

    def test_reread(self, golden, trained):
        facts = reproducibility.reread(trained.run.directory)
        golden.check(
            "projectreread",
            {
                "facts": facts,
                "judge": reproducibility.judge(facts, facts),
            },
            masked=CLOCK,
        )

    def test_verify(self, golden, trained, monkeypatch):
        monkeypatch.setenv("SCMLE_CONFIRMATIONS", str(trained.base / "c2"))
        golden.check(
            "projectverify",
            scmle.api.project.Project.verify(trained.run.directory),
        )

    def test_resume(self, golden, trainer, tmp_path):
        frame = trainer.people(seed=1)
        project = trainer.project(frame, tmp_path / "project")
        directory = support.interrupt(project)
        resumed = scmle.api.project.Project.resume(directory, frame)
        golden.check(
            "projectresume",
            {
                "state": resumed.state,
                "model": resumed.model,
                "tally": resumed.tally(),
                "summary": resumed.summary(),
            },
        )

    def test_refusals(self, golden, trainer, tmp_path):
        frame = trainer.people(40)
        golden.check(
            "projectrefusals",
            {
                "target": golden.outcome(
                    scmle.api.project.Project,
                    frame,
                    "absent",
                    directory=tmp_path,
                ),
                "budget": golden.outcome(
                    scmle.api.project.Project,
                    frame,
                    "y",
                    budget=-1,
                    directory=tmp_path,
                ),
                "resume": golden.outcome(
                    scmle.api.project.Project.resume, tmp_path / "none"
                ),
                "verify": golden.outcome(
                    scmle.api.project.Project.verify, tmp_path / "none"
                ),
            },
        )


class TestKeywords:
    def test_keywords(self, golden):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            modern = keywords.modernize({"time_budget": 5, "seed": 1})
            unchanged = keywords.modernize({"budget": 5})
            attribute = keywords.recall(
                scmle.api.project.Project, "time_budget"
            )
        golden.check(
            "projectkeywords",
            {
                "modern": modern,
                "unchanged": unchanged,
                "recall": attribute,
                "warnings": [str(w.message) for w in caught],
                "both": golden.outcome(
                    keywords.modernize, {"time_budget": 5, "budget": 6}
                ),
                "unknown": golden.outcome(
                    keywords.recall, scmle.api.project.Project, "nothing"
                ),
                "former": keywords.FORMER,
            },
        )


class TestPredict:
    def test_predict(self, golden, trained):
        rows = trained.frame.drop(columns="y").head(8)
        model = scmle.api.predict.load(trained.saved, trusted=True)
        golden.check(
            "projectpredict",
            {
                "info": model.info,
                "schema": model.schema,
                "predict": scmle.api.predict.predict(
                    trained.saved, rows, trusted=True
                ),
                "score": scmle.api.predict.score(
                    trained.saved, rows, trusted=True
                ),
                "untrusted": golden.outcome(
                    scmle.api.predict.load, trained.saved
                ),
                "missing": golden.outcome(
                    scmle.api.predict.predict,
                    trained.saved,
                    pandas.DataFrame({"a": [1.0]}),
                    trusted=True,
                ),
            },
            masked=(
                *CLOCK,
                "pipeline.joblib",
                "model_manifest.json",
                "novelty.joblib",
                "conformal.json",
                "coverage_report.json",
                "reference.json",
            ),
        )
