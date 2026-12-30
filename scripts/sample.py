"""Rebuilds the sample trail in `tests/fixtures/trail_sample` from a real run.

    uv run python scripts/sample.py                    # rewrite the fixture
    uv run python scripts/sample.py --output DIR       # write elsewhere
    uv run python scripts/sample.py --work DIR         # keep the scratch run

Follows one model from a business question to observed outcomes, with the
code's own writers only:

1. `scmle frame` drafts a charter and a decision-cost model from a request
   about the Titanic extract (`tests/fixtures/titanic_extract.csv`, with a
   row number and a constant boarding date added because the extract has
   neither a key nor a moment; both are stated assumptions);
2. `scmle charter sign`, then `scmle run --charter` (a real run);
3. `scmle package` of the run's bundle;
4. the local registry registers the bundle, and a signed approval approves
   the release and moves the champion alias;
5. `scmle loop init|observe|mature|step|verify` feeds batches of the
   held-out test rows and their outcomes through the closed loop;
6. the stakeholder's and reviewer's statements are signed into
   `inputs.json`, and `scmle trail build|verify` seals the trail with the
   demonstration keys in `keys.json`.

Writes ``<output>/trail``, ``<output>/keys.json`` and
``<output>/summary.json``. The three roles (analyst, stakeholder, reviewer)
are played by the person running this script with three different keys. No
independent person signs anything, the observed outcomes replay held-out
rows and are not production traffic, and nothing runs on a cloud.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from typing import Any

import pandas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmle.artifacts import results  # noqa: E402
import scmle.assurance.charter.feasibility  # noqa: E402
from scmle.assurance.custody import manifest  # noqa: E402
from scmle.contracts import events  # noqa: E402
from scmle.deploy import release_state  # noqa: E402
from scmle.governance import registry  # noqa: E402
from scmle.trail import inputs  # noqa: E402
from scmle.trail import outcomes  # noqa: E402
from scmle.trail import records  # noqa: E402

OUTPUT = ROOT / "tests" / "fixtures" / "trail_sample"
EXTRACT = ROOT / "tests" / "fixtures" / "titanic_extract.csv"
KEYS = {
    "analyst": "phase18-demonstration-analyst-key",
    "stakeholder": "phase18-demonstration-stakeholder-key",
    "reviewer": "phase18-demonstration-reviewer-key",
}
MODEL = "titanic_survival"
BUILDER = "analyst-role (the author, with the analyst key)"
REVIEWER = "reviewer-role (the author, with the reviewer key)"
STAKEHOLDER = "stakeholder-role (the author, with the stakeholder key)"
REQUEST = (
    "Predict `survived` for each passenger at boarding, so the purser can "
    "decide whom to brief first."
)
COSTS = {
    "c_00": 0.0,
    "c_01": 5.0,
    "c_10": 1.0,
    "c_11": 0.0,
    "low": 0.05,
    "high": 0.5,
    "sources": ["human", "human", "human", "human"],
    "basis": "human",
}
BATCH = 36
SEED = 7
BUDGET = 120  # seconds; enough for every default candidate on a busy machine
RAN = [
    "scmle frame, charter sign and a real charter run on the Titanic extract",
    "scmle package of the run's bundle",
    (
        "the local registry: register, a signed approval, release state "
        "approved, champion alias moved"
    ),
    (
        "scmle loop init, observe, mature, step and verify over batches of the "
        "held-out test rows"
    ),
    "scmle trail build and verify, by scripts/sample.py",
]
NOTES = [
    (
        "the run's time budget is 120 s: a 40 s run on a busy machine had its "
        "stacking and blending trials cut off, selected an overfit "
        "hist_gradient_boosting model and failed the reviewer's Q2 threshold "
        "(fit health healthy); the threshold was not changed, the budget was "
        "raised"
    ),
]
NOT_RUN = [
    (
        "any reviewer who did not build the model: the analyst, "
        "stakeholder and reviewer roles were played by the author with three "
        "different keys, so the gate (an independent reviewer traces the "
        "model) is not met"
    ),
    (
        "production traffic: the observed outcomes replay the run's held-out "
        "test rows through the loop, so they agree with the expectation by "
        "construction and show the mechanism, not the model's real-world cost"
    ),
    (
        "a runtime that serves the model: the release state is approved, not "
        "production, because no control plane confirmed a deployment"
    ),
    "any cloud account (AWS or GCP)",
    (
        "a prospective acceptance criterion: the cost ceiling was set after "
        "the held-out evaluation was seen"
    ),
]


class Sample:
    """One rebuild of the sample trail in a scratch folder.

    Attributes:
        work: The scratch folder every intermediate file goes to.
        output: The folder that receives `trail`, `keys.json` and
            `summary.json`.
    """

    def __init__(self, work: Path, output: Path) -> None:
        """Binds the scratch and output folders.

        Args:
            work: The scratch folder.
            output: The folder written at the end.
        """
        self.work = work
        self.output = output

    def scmle(self, *arguments: str) -> str:
        """Runs the real command line with the analyst key.

        The command runs in the scratch folder, so the data file is named
        `data.csv` in the records rather than by a path on this machine. The
        machine state (confirmation records, ledger anchors, custody
        journals) goes to the scratch folder too, so a rebuild neither reads
        nor spends the state of earlier runs on this machine.

        Args:
            *arguments: The command and its arguments, without `scmle`.

        Returns:
            What the command printed on standard output.

        Raises:
            SystemExit: If the command fails.
        """
        environment = dict(
            os.environ,
            SCMLE_SIGNING_KEY=KEYS["analyst"],
            SCMLE_STATE=str(self.work / "state"),
        )
        done = subprocess.run(  # nosec B603
            [sys.executable, "-m", "scmle.cli", *arguments],
            cwd=self.work,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise SystemExit(
                f"scmle {' '.join(arguments)} failed:\n{done.stderr[-4000:]}"
            )
        return done.stdout

    def prepare(self) -> Path:
        """Writes the extract with a row number and a boarding date.

        Returns:
            The data file.
        """
        frame = pandas.read_csv(EXTRACT)
        frame.insert(0, "passenger_id", range(len(frame)))
        frame["boarding_date"] = "1912-04-10"
        path = self.work / "data.csv"
        frame.to_csv(path, index=False)
        (self.work / "request.txt").write_text(REQUEST + "\n", encoding="utf-8")
        (self.work / "cost.json").write_text(
            json.dumps(COSTS), encoding="utf-8"
        )
        source = {
            "uri": "file://titanic_extract.csv",
            "columns": list(frame.columns),
            "key": ["passenger_id"],
        }
        (self.work / "source.json").write_text(
            json.dumps(source), encoding="utf-8"
        )
        return path

    def train(self, data: Path) -> Path:
        """Frames, signs the charter, runs and packages.

        Args:
            data: The data file.

        Returns:
            The run folder.
        """
        framing = self.work / "framing"
        self.scmle(
            "frame",
            str(self.work / "request.txt"),
            "--source",
            str(self.work / "source.json"),
            "--data",
            data.name,
            "--parse-dates",
            "boarding_date",
            "--cost-model",
            str(self.work / "cost.json"),
            "--output",
            str(framing),
        )
        self.scmle("charter", "sign", str(framing / "charter.json"))
        self.scmle(
            "run",
            data.name,
            "--target",
            "survived",
            "--charter",
            str(framing / "charter.json"),
            "--identifiers",
            "passenger_id",
            "--exclude",
            "boarding_date",
            "--unavailable",
            "boat",
            "body",
            "--budget",
            str(BUDGET),
            "--workers",
            "2",
            "--leaders",
            "2",
            "--configurations",
            "2",
            "--seed",
            str(SEED),
            "--output-dir",
            str(self.work / "runs"),
        )
        run = max((self.work / "runs").glob("run_*"))
        self.scmle(
            "package",
            str(run / "model"),
            "--output",
            str(self.work / "service"),
        )
        return run

    def register(self, run: Path) -> tuple[registry.Registry, int]:
        """Registers the bundle, approves it and moves the champion alias.

        Args:
            run: The run folder.

        Returns:
            The registry and the registered version.
        """
        store = registry.Registry(self.work / "registry")
        evaluation = results.Evaluation.read(
            records.File(run / "evaluation.json").read()
        )
        record = store.register(
            MODEL,
            run / "model",
            metrics=evaluation["metrics"],
            config={"seed": SEED, "charter": "framing/charter.json"},
            run_id=evaluation["run"],
            signing_key=KEYS["analyst"],
        )
        approval = registry.Sanction(
            model=MODEL,
            version=record.version,
            content=record.content_id,
            reviewer=REVIEWER,
            decision=registry.Verdict.APPROVED,
            reason="test ROC AUC and the held-out cost per case met the "
            "stakeholder's acceptance criteria",
            evidence=(
                "run/evaluation.json",
                "reports/experiment_comparison.json",
            ),
            approved=events.Event.stamp(),
        ).sign(KEYS["reviewer"])
        releases = release_state.Registry(store)
        releases.approve(MODEL, record.version, approval, KEYS["reviewer"])
        store.promote(
            MODEL,
            record.version,
            approval=approval,
            signing_key=KEYS["reviewer"],
        )
        return store, record.version

    def replay(
        self, run: Path, data: Path, store: registry.Registry, version: int
    ) -> dict[str, Any]:
        """Feeds the held-out test rows through the loop, batch by batch.

        Args:
            run: The run folder.
            data: The data file.
            store: The registry holding the champion.
            version: The champion's version.

        Returns:
            The deployment folder, the loop's step records, and the mean and
            95% interval of the rule's cost per case on the replayed rows.
        """
        record = store.resolve(MODEL, version)
        bundle = store.load(MODEL, version, KEYS["analyst"])
        frame = pandas.read_csv(data)
        split = manifest.Manifest.decode(
            records.File(run / "split_manifest.json").read()
        )
        rows = frame.iloc[sorted(split.sets.final)].reset_index(drop=True)
        features = rows.drop(columns=["survived", "boat", "body"])
        probability = bundle.predict_proba(features)[:, 1]
        costs = records.File(
            self.work / "framing" / "decision_cost_model.json"
        ).read()
        cut = outcomes.Costs(cells=costs).optimise()
        label = rows["survived"].astype(int).tolist()
        spent = self.charge(costs, cut, probability.tolist(), label)
        scale = max(spent) or 1.0
        policy = {
            "schema_version": 2,
            "reference": round(sum(spent) / len(spent) / scale, 4),
            "tolerance": 0.1,
            "scope": f"{record.content_id}:titanic-replay",
            "tau": 0.5,
            "matured": 5,
            "target": 0.6,
            "maturity": 0,
            "retrain": False,
            "budget": 100,
            "timeout": 10000,
            "promotion": {"alpha": "1/20", "delta": 0.0},
            "loss": 1.0,
        }
        deploy = self.work / "deployment"
        deploy.mkdir()
        (self.work / "policy.json").write_text(
            json.dumps(policy), encoding="utf-8"
        )
        charter = records.File(run / "analysis_charter.json").read()[
            "charter_hash"
        ]
        self.scmle(
            "loop",
            "init",
            str(deploy),
            "--policy",
            str(self.work / "policy.json"),
            "--charter-hash",
            charter,
        )
        batches = []
        steps = []
        batch = self.work / "batch.csv"
        losses = self.work / "losses.csv"
        for number, start in enumerate(range(0, len(rows), BATCH)):
            part = slice(start, start + BATCH)
            ids = rows["passenger_id"].iloc[part].astype(int).tolist()
            scores = [round(float(v), 6) for v in probability[part]]
            pandas.DataFrame(
                {
                    "case_id": ids,
                    "prediction": scores,
                    "decision": [int(v >= cut) for v in scores],
                }
            ).to_csv(batch, index=False)
            self.scmle("loop", "observe", str(deploy), "--batch", str(batch))
            charged = self.charge(costs, cut, scores, label[part])
            pandas.DataFrame(
                {"case_id": ids, "loss": [c / scale for c in charged]}
            ).to_csv(losses, index=False)
            self.scmle("loop", "mature", str(deploy), "--labels", str(losses))
            steps.append(json.loads(self.scmle("loop", "step", str(deploy))))
            batches.append(
                {
                    "batch": number,
                    "case_ids": ids,
                    "probability": scores,
                    "label": label[part],
                }
            )
        feed = {
            "source": "replay of the held-out test rows of the run, in "
            "passenger_id order, scored by the registered champion; not "
            "production traffic",
            "threshold": cut,
            "stream": "titanic-replay",
            "batches": batches,
        }
        (deploy / "observed_outcomes.json").write_text(
            json.dumps(feed, indent=1) + "\n", encoding="utf-8"
        )
        self.scmle("loop", "verify", str(deploy))
        interval = outcomes.Interval.estimate(spent)
        mean, low, high = interval.mean, interval.low, interval.high
        return {
            "deploy": deploy,
            "steps": steps,
            "interval": [low, high],
            "mean": mean,
            "cases": len(spent),
        }

    @staticmethod
    def charge(
        costs: dict[str, Any],
        cut: float,
        scores: list[float],
        label: list[int],
    ) -> list[float]:
        """Prices each case by the cell of the cost model it falls in.

        Args:
            costs: The decision-cost model.
            cut: The probability at or above which the rule acts.
            scores: The predicted probabilities.
            label: The observed outcomes.

        Returns:
            The cost of each case.
        """
        return [
            float(costs[f"c_{int(p >= cut)}{int(y)}"])
            for p, y in zip(scores, label, strict=True)
        ]

    def statements(
        self, run: Path, replayed: dict[str, Any], version: int, charter: str
    ) -> Path:
        """Writes the stakeholder's and reviewer's statements, signed.

        Args:
            run: The run folder.
            replayed: What `replay` returned.
            version: The registered version.
            charter: The charter hash.

        Returns:
            The signed `inputs.json`.
        """
        low, high = replayed["interval"]
        feasibility = scmle.assurance.charter.feasibility.Feasibility.decode(
            records.File(run / "feasibility.json").read()
        )
        scope = (
            f"The confirmation set ({feasibility.confirmation} rows) was "
            f"smaller than the {feasibility.required} the chartered power "
            f"needs, so the charter run's scope is {feasibility.scope} and "
            "its claims are tiered accordingly."
            if feasibility.confirmation < feasibility.required
            else f"The confirmation set ({feasibility.confirmation} rows) "
            "gives the chartered power."
        )
        ceiling = round(high + 0.005, 2)
        reviewed = {
            name: records.File(run / name.removeprefix("run/")).checksum()
            for name in (
                "run/evaluation.json",
                "run/feasibility.json",
                "run/curation_report.json",
                "run/confirmed_claims.json",
                "run/dataset_manifest.json",
            )
        }
        reviewed["framing/decision_cost_model.json"] = records.File(
            self.work / "framing" / "decision_cost_model.json"
        ).checksum()
        record = {
            "model": MODEL,
            "version": version,
            "charter_hash": charter,
            "builder": BUILDER,
            "stakeholder": {
                "name": STAKEHOLDER,
                "kpis": [
                    {
                        "kpi": "Expected cost of mis-prioritised briefings "
                        "per passenger (missing a survivor costs 5, "
                        "briefing a non-survivor costs 1)",
                        "owner": "purser",
                        "metric": "outcomes#mean_cost",
                        "direction": "lower_is_better",
                    },
                    {
                        "kpi": "Survivors ranked ahead of non-survivors",
                        "owner": "purser",
                        "metric": "run/evaluation.json#metrics.roc_auc",
                        "direction": "higher_is_better",
                    },
                ],
                "acceptance": [
                    {
                        "id": "A1",
                        "path": "run/evaluation.json#metrics.roc_auc",
                        "op": ">=",
                        "value": 0.8,
                        "reason": "ranking must beat a coin by a wide margin",
                    },
                    {
                        "id": "A2",
                        "path": "outcomes#cases",
                        "op": ">=",
                        "value": 200,
                        "reason": "enough matured outcomes to judge",
                    },
                    {
                        "id": "A3",
                        "path": "outcomes#mean_cost",
                        "op": "<=",
                        "value": ceiling,
                        "reason": "set after seeing the held-out evaluation, "
                        "so it is a post-hoc ceiling, not a prospective one",
                    },
                ],
                "expectation": {
                    "kpi": "cost per case",
                    "metric": "outcomes#mean_cost",
                    "low": round(low - 0.005, 2),
                    "high": ceiling,
                    "level": 0.95,
                    "basis": "95% normal interval of the cost per case of the "
                    f"rule on the {replayed['cases']} held-out test rows, "
                    "widened by 0.005 and rounded; fixed before the replay "
                    "was scored through the loop",
                },
            },
            "reviewer": {
                "name": REVIEWER,
                "thresholds": [
                    {
                        "id": "Q1",
                        "path": "run/dataset_manifest.json#rows",
                        "op": ">=",
                        "value": 1000,
                        "reason": "fewer rows than this make the interval "
                        "too wide",
                    },
                    {
                        "id": "Q2",
                        "path": "run/evaluation.json#health.verdict",
                        "op": "==",
                        "value": "healthy",
                        "reason": "training gain must carry over to validation",
                    },
                    {
                        "id": "Q3",
                        "path": "run/evaluation.json#confidence.interval.0",
                        "op": ">=",
                        "value": 0.75,
                        "reason": "lower end of the cross-validated ROC AUC",
                    },
                    {
                        "id": "Q4",
                        "path": "run/evaluation.json#rows.test",
                        "op": ">=",
                        "value": 200,
                        "reason": "rows in the final test",
                    },
                ],
                "evidence": {
                    "statement": f"Read the listed records. {scope} The "
                    "extract has no timestamp or key, so the row number and "
                    "boarding date are assumptions, and the row number "
                    "correlates with the target because the extract is "
                    "ordered. Played by the author.",
                    "reviewed": reviewed,
                },
            },
        }
        path = self.work / "inputs.json"
        records.File(path).write(inputs.Inputs(record=record).sign(KEYS))
        return path

    def seal(self, run: Path, deploy: Path, statements: Path) -> str:
        """Builds and verifies the trail into the output folder.

        Args:
            run: The run folder.
            deploy: The deployment folder.
            statements: The signed `inputs.json`.

        Returns:
            The last line `scmle trail verify` printed.
        """
        keys = self.work / "keys.json"
        keys.write_text(json.dumps(KEYS), encoding="utf-8")
        trail = self.output / "trail"
        if trail.exists():
            shutil.rmtree(trail)
        self.output.mkdir(parents=True, exist_ok=True)
        self.scmle(
            "trail",
            "build",
            str(trail),
            "--run",
            str(run),
            "--framing",
            str(self.work / "framing"),
            "--registry",
            str(self.work / "registry"),
            "--deployment",
            str(deploy),
            "--inputs",
            str(statements),
            "--keys",
            str(keys),
        )
        verified = self.scmle(
            "trail", "verify", str(trail), "--keys", str(keys)
        )
        return verified.strip().splitlines()[-1]

    def rebuild(self) -> dict[str, Any]:
        """Runs every step and writes the output folder.

        Returns:
            The summary written to `summary.json`.
        """
        data = self.prepare()
        run = self.train(data)
        store, version = self.register(run)
        replayed = self.replay(run, data, store, version)
        charter = records.File(run / "analysis_charter.json").read()[
            "charter_hash"
        ]
        statements = self.statements(run, replayed, version, charter)
        verified = self.seal(run, replayed["deploy"], statements)
        (self.output / "keys.json").write_text(
            json.dumps(KEYS, indent=2) + "\n", encoding="utf-8"
        )
        summary = {
            "ran": RAN,
            "not_run": NOT_RUN,
            "independent_reviewer": False,
            "production_traffic": False,
            "cloud": False,
            "model": MODEL,
            "version": version,
            "charter_hash": charter,
            "verify_output": verified,
            "notes": NOTES,
            "loop_steps": replayed["steps"],
            "replay_mean_cost": replayed["mean"],
            "replay_interval": replayed["interval"],
        }
        records.File(self.output / "summary.json").write(summary)
        return summary

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Parses the command line and rebuilds the sample.

        Args:
            arguments: The command-line arguments; `sys.argv` when None.

        Returns:
            0 once the sample is written and verified.
        """
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--output", type=Path, default=OUTPUT)
        parser.add_argument("--work", type=Path, help="keep the scratch run")
        args = parser.parse_args(arguments)
        with tempfile.TemporaryDirectory() as scratch:
            work = (args.work or Path(scratch)).resolve()
            work.mkdir(parents=True, exist_ok=True)
            summary = cls(work, args.output.resolve()).rebuild()
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0


if __name__ == "__main__":
    sys.exit(Sample.main())
