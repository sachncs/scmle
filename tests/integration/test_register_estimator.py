"""Any scikit-learn-compatible estimator can join a run in one call."""

import pickle

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import linear_model
from sklearn import naive_bayes
import support

from scmle.contracts import errors
from scmle.contracts import search
import scmle.models.custom
from scmle.runtime import plugins


class WrongLength(base.ClassifierMixin, base.BaseEstimator):
    """Breaks the contract: predictions are one row short."""

    def fit(self, features, target):
        self.classes_ = numpy.unique(target)
        return self

    def predict(self, features):
        return numpy.zeros(len(features) - 1)


class TestRegisterEstimator:
    """The register estimator tests."""

    @pytest.fixture(autouse=True)
    def clean_registry(self):
        yield
        for name in ("gaussian_nb", "bayes_ridge", "broken"):
            plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, name)

    @staticmethod
    def frame(rows=500, seed=0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        data["y"] = (data.a + data.b + rng.normal(0, 0.5, rows) > 0).astype(int)
        return data

    def test_a_registered_classifier_competes_in_a_run(self, tmp_path):
        scmle.models.custom.Registration(
            name="gaussian_nb", classifier=naive_bayes.GaussianNB
        ).register()

        result = support.make_project(
            self.frame(), "y", budget=300, directory=tmp_path
        ).run()

        ran = [t for t in result.trials if t.model == "gaussian_nb"]
        assert ran and ran[0].status.value == "ok"

    def test_a_registered_regressor_gets_a_search_space(self, tmp_path):
        space = search.Space(
            parameters=(
                search.Real(name="alpha_1", low=1e-8, high=1e-3, log=True),
            )
        )
        adapter = scmle.models.custom.Registration(
            name="bayes_ridge",
            regressor=linear_model.BayesianRidge,
            space=space,
        ).register()

        rng = numpy.random.default_rng(1)
        data = pandas.DataFrame(
            {"a": rng.normal(size=400), "b": rng.normal(size=400)}
        )
        data["y"] = 3 * data.a - data.b + rng.normal(0, 0.1, 400)
        result = support.make_project(
            data,
            "y",
            task="regression",
            budget=300,
            directory=tmp_path,
        ).run()

        assert adapter.space is space
        assert any(t.model == "bayes_ridge" for t in result.trials)

    def test_an_estimator_that_breaks_the_contract_is_refused_with_the_check(
        self,
    ):
        # Enforces docs/ARCHITECTURE.md:221.
        with pytest.raises(errors.ConfigError, match="wrong length"):
            scmle.models.custom.Registration(
                name="broken", classifier=WrongLength
            ).register()

        assert "broken" not in plugins.REGISTRY.entries(plugins.Kind.ESTIMATORS)

    def test_builtin_names_and_duplicates_are_refused(self):
        with pytest.raises(errors.ConfigError, match="built-in"):
            scmle.models.custom.Registration(
                name="random_forest", classifier=naive_bayes.GaussianNB
            ).register()
        scmle.models.custom.Registration(
            name="gaussian_nb", classifier=naive_bayes.GaussianNB
        ).register()
        with pytest.raises(errors.ConfigError, match="already registered"):
            scmle.models.custom.Registration(
                name="gaussian_nb", classifier=naive_bayes.GaussianNB
            ).register()
        scmle.models.custom.Registration(
            name="gaussian_nb", classifier=naive_bayes.GaussianNB
        ).register(replace=True)

    def test_a_class_is_required(self):
        with pytest.raises(errors.ConfigError, match="classifier class"):
            scmle.models.custom.Registration(name="gaussian_nb").register()

    def test_the_adapter_survives_pickling_for_trial_processes(self):
        adapter = scmle.models.custom.Registration(
            name="gaussian_nb", classifier=naive_bayes.GaussianNB
        ).register()

        restored = pickle.loads(pickle.dumps(adapter))

        assert restored.name == "gaussian_nb"
        assert restored.capabilities == adapter.capabilities

    def test_a_registered_model_runs_under_hard_enforcement(self, tmp_path):
        scmle.models.custom.Registration(
            name="gaussian_nb", classifier=naive_bayes.GaussianNB
        ).register()

        result = support.make_project(
            self.frame(),
            "y",
            budget=300,
            directory=tmp_path,
            enforcement="hard",
        ).run()

        ran = [t for t in result.trials if t.model == "gaussian_nb"]
        assert ran and ran[0].status.value == "ok"
