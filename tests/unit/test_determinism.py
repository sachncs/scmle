"""Stage products digest the same in two clean runs on the same input.

The kill -9 evidence found three products whose digests differed between
clean runs (the blueprint's free-disk reading, the evaluation's stamps and
readings, the package's stamped files) and kept products that, with no
signing key, could never be resumed. These tests pin each fix; the
end-to-end comparison of two runs is in
`tests/integration/test_reruns.py`.
"""

import dataclasses
import json
import pickle  # nosec B403 -- builds a hostile payload to prove it never runs

import pytest

from scmle import envelope
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import lineage
from scmle.contracts import signing
from scmle.pipeline import products
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import selecting

KEY = "a test signing key that is long enough"


class Pending:
    """Stands in for a pending confirmation, which has no JSON form."""


@dataclasses.dataclass(frozen=True)
class Tally(products.Kept):
    """A kept product with a JSON form, as `training.Search` can have."""

    trials: list[experiments.Trial]
    counter: int

    def record(self):
        return {
            "trials": [trial.encode() for trial in self.trials],
            "counter": self.counter,
        }

    @classmethod
    def rebuild(cls, record):
        return cls(
            [experiments.Trial.decode(trial) for trial in record["trials"]],
            int(record["counter"]),
        )


class TestDeterminism:
    """The determinism tests."""

    @pytest.fixture
    def keyless(self, monkeypatch):
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)

    @pytest.fixture
    def keyed(self, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)

    @staticmethod
    def environment(disk):
        return capabilities.Environment(
            extras=frozenset({"core"}),
            cores=8,
            memory=16.0,
            disk=disk,
            available=None,
            online=None,
        )

    @staticmethod
    def blueprint(disk):
        registry = capabilities.Registry()
        registry.bind(TestDeterminism.environment(disk))
        plan = experiments.Plan(
            identifier="plan_1",
            task="binary",
            metric="roc_auc",
            validation="stratified_kfold",
            candidates=("logistic_regression",),
            budget=300,
        )
        return planning.Blueprint.make(plan, (), registry, ())

    @pytest.mark.parametrize("fixture", ["keyed", "keyless"])
    def test_a_blueprint_digest_leaves_out_the_free_disk_reading(
        self, request, fixture, tmp_path
    ):
        request.getfixturevalue(fixture)
        path = tmp_path / "03-planning.product"
        first = self.blueprint(412.25).save(path)
        assert first == self.blueprint(398.5).save(path)

    def test_a_blueprint_digest_still_follows_its_plan(self, keyed, tmp_path):
        path = tmp_path / "03-planning.product"
        made = self.blueprint(412.25)
        other = dataclasses.replace(
            made, plan=dataclasses.replace(made.plan, budget=600)
        )
        assert made.save(path) != other.save(path)

    def test_a_keyed_blueprint_still_loads_from_its_envelope(
        self, keyed, tmp_path
    ):
        path = tmp_path / "03-planning.product"
        made = self.blueprint(412.25)
        digest = made.save(path)
        loaded = planning.Blueprint.load(path, digest)
        assert loaded == made

    @pytest.mark.parametrize(
        "key",
        [
            "elapsed",
            "generated",
            "timestamp",
            "latency",
            "observed_peak_gb",
            "fit_seconds",
        ],
    )
    def test_stamps_and_readings_are_left_out_of_a_digest(self, key):
        record = {"metrics": {"auc": 0.9, key: 1.0}}
        other = {"metrics": {"auc": 0.9, key: 2.0}}
        digest = products.Canon(value=record).digest()
        assert digest == products.Canon(value=other).digest()
        changed = {"metrics": {"auc": 0.8, key: 1.0}}
        assert digest != products.Canon(value=changed).digest()

    @staticmethod
    def graph(stamp):
        found = lineage.Graph()
        found.add(
            lineage.Node(
                identifier="model", kind=lineage.Kind.MODEL, digest="m" * 64
            )
        )
        found.add(
            lineage.Node(
                identifier="evaluation",
                kind=lineage.Kind.EVALUATION,
                digest=stamp,
            )
        )
        return found

    @staticmethod
    def package(stamp, auc=0.9, model="m"):
        evaluation = {
            "metrics": {"auc": auc},
            "generated": stamp,
            "release": {
                "attestation": {"digests": {"sbom": stamp}, "signed": False}
            },
        }
        found = TestDeterminism.graph(stamp * 64)
        if model != "m":
            found = lineage.Graph()
            found.add(
                lineage.Node(
                    identifier="model",
                    kind=lineage.Kind.MODEL,
                    digest=model * 64,
                )
            )
            found.add(
                lineage.Node(
                    identifier="evaluation",
                    kind=lineage.Kind.EVALUATION,
                    digest=stamp * 64,
                )
            )
        return packaging.Package(
            bundle=None, result=None, graph=found, evaluation=evaluation
        )

    def test_a_package_digest_leaves_out_stamped_files(self, tmp_path):
        path = tmp_path / "09-packagestage.product"
        assert self.package("a").save(path) == self.package("b").save(path)
        assert self.package("a").save(path) != self.package("a", auc=0.8).save(
            path
        )
        assert self.package("a").save(path) != self.package(
            "a", model="n"
        ).save(path)

    @staticmethod
    def tally(seconds=0.5, score=0.75):
        trial = experiments.Trial(
            identifier="trial_001",
            model="logistic_regression",
            status=experiments.Termination.OK,
            metric="roc_auc",
            score=score,
            seconds=seconds,
        )
        return Tally([trial], 1)

    def test_with_no_key_a_kept_product_with_a_json_form_resumes(
        self, keyless, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        made = self.tally()
        digest = made.save(path)
        assert path.read_bytes().startswith(products.JSON)
        loaded = Tally.load(path, digest)
        assert loaded is not None
        # a trial's unset deviation is NaN, which never equals itself
        assert loaded.text() == made.text()
        assert loaded.trials[0].seconds == pytest.approx(0.5)

    def test_a_kept_json_product_that_was_edited_is_not_rebuilt(
        self, keyless, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        digest = self.tally().save(path)
        stored = json.loads(path.read_text())
        stored["record"]["trials"][0]["score"] = 0.99
        path.write_text(json.dumps(stored))
        assert Tally.load(path, digest) is None

    def test_a_keyed_resume_never_reads_a_kept_json_product(
        self, keyless, monkeypatch, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        digest = self.tally().save(path)
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        assert Tally.load(path, digest) is None

    def test_with_no_key_an_unsigned_pickle_is_still_never_unpickled(
        self, keyless, tmp_path
    ):
        class Hostile:
            def __reduce__(self):
                return (pytest.fail, ("an unsigned pickle was executed",))

        path = tmp_path / "04-trainstage.product"
        payload = pickle.dumps({"trials": Hostile(), "counter": 1})
        envelope.Envelope(
            meta={"product": "Tally", "digest": "d"}, payload=payload
        ).seal(path)
        assert Tally.load(path, "d") is None

    def test_a_product_without_a_json_form_is_pickled_and_not_resumed_keyless(
        self, keyless, tmp_path
    ):
        path = tmp_path / "05-selectstage.product"
        # a charter run's pending confirmation holds rows: no JSON form
        made = selecting.Choice(
            selected=None,
            refits={},
            front=None,
            ledger=Pending(),
            outcomes=[],
            skipped=[],
        )
        digest = made.save(path)
        assert path.read_bytes().startswith(envelope.MAGIC)
        assert selecting.Choice.load(path, digest) is None

    def test_describe_refuses_what_has_no_json_form(self):
        with pytest.raises(errors.KindError, match="no JSON form"):
            products.Canon.describe(object())

    def test_a_trial_fit_duration_is_left_out_of_a_kept_digest(
        self, keyless, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        assert self.tally(seconds=0.5).save(path) == self.tally(
            seconds=0.7
        ).save(path)

    def test_a_trial_score_stays_in_a_kept_digest(self, keyless, tmp_path):
        path = tmp_path / "04-trainstage.product"
        assert self.tally(score=0.75).save(path) != self.tally(score=0.7).save(
            path
        )
