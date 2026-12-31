"""Bundle loading refuses what is not authentic (threat model, C12 links)."""

import numpy
import pandas
import pytest

import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.signing
import scmle.models.registry
from scmle.preparation import preprocessing

PLAN = data.Blueprint(numeric=("num",), categorical=("cat",))
KEY = "link-bundle-signing-key"


class TestLinkBundle:
    """The link bundle tests."""

    @pytest.fixture
    def trained(self):
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"num": rng.normal(size=200), "cat": rng.choice(["a", "b"], 200)}
        )
        target = pandas.Series((features.num > 0).astype(int))
        registry = scmle.models.registry.Catalog.stock()
        pipe = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(registry.get("random_forest"), tasks.Task.BINARY, 0)
            .fit(features, target)
        )
        return scmle.artifacts.bundle.Bundle.create(
            pipe, PLAN, features, "y", "binary_classification", "roc_auc", "rf"
        )

    def test_loading_is_refused_unless_signed_or_vouched_for(
        self, trained, tmp_path, monkeypatch
    ):
        # Enforces website/src/pages/docs/threat-model.astro:6.
        monkeypatch.delenv(
            scmle.contracts.signing.SIGNING_KEY_ENV, raising=False
        )
        monkeypatch.delenv(
            scmle.contracts.signing.SIGNING_KEY_FILE_ENV, raising=False
        )
        unsigned = trained.save(tmp_path / "unsigned")
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            scmle.artifacts.bundle.Bundle.load(unsigned)
        # The two routes the row names: the caller vouches, or the HMAC verifies.
        assert scmle.artifacts.bundle.Bundle.load(unsigned, trusted=True).info
        signed = trained.save(tmp_path / "signed", signing_key=KEY)
        assert scmle.artifacts.bundle.Bundle.load(signed, signing_key=KEY).info
