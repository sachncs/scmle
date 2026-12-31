"""No rare category reaches the schema, the reference or a fitted encoder."""

import json
import pickle

import numpy
import pandas
from sklearn import pipeline
from sklearn.linear_model import LogisticRegression

from scmle.contracts import artifacts
from scmle.contracts import data
from scmle.data import reference
from scmle.preparation import anonymity
from scmle.preparation import preprocessing

RARE = ("Gashrygashter", "Thelgashwylwyl")


class TestLeaks:
    """The leaks tests."""

    @staticmethod
    def frame() -> pandas.DataFrame:
        """Two common regions, two rare ones, and a numeric column."""
        region = ["east"] * 40 + ["north"] * 40 + [RARE[0]] + [RARE[1]] * 2
        rows = len(region)
        return pandas.DataFrame(
            {
                "region": region,
                "amount": numpy.linspace(0.0, 1.0, rows),
            }
        )

    def test_conceal_keeps_common_levels_and_tokens_rare_ones(self):
        key = artifacts.Cloak.derive({"region": {"east": 40, RARE[0]: 1}}).key
        stored = artifacts.Cloak(key=key).conceal({"east": 40, RARE[0]: 1})
        assert stored["east"] == "east"
        assert stored[RARE[0]] == artifacts.Cloak(key=key).token(RARE[0])
        assert RARE[0] not in stored[RARE[0]]
        assert stored[RARE[0]].startswith(artifacts.MARK)
        assert artifacts.Cloak(key=key).conceal({RARE[0]: artifacts.FLOOR}) == {
            RARE[0]: RARE[0]
        }

    def test_the_schema_admits_a_rare_level_it_stores_only_as_a_token(self):
        key = artifacts.Cloak.derive({"region": {"east": 40, RARE[0]: 1}}).key
        stored = artifacts.Cloak(key=key).conceal({"east": 40, RARE[0]: 1})
        schema = artifacts.Interface(
            target="y",
            task="binary",
            numeric=(),
            categorical=("region",),
            dtypes={"region": "object"},
            categories={"region": sorted(stored.values())},
            classes=(0, 1),
            salt=key,
        )
        written = json.dumps(schema.encode())
        assert RARE[0] not in written
        rebuilt = artifacts.Interface.decode(json.loads(written))
        assert rebuilt == schema
        assert rebuilt.admits("region", RARE[0])
        assert rebuilt.admits("region", "east")
        assert not rebuilt.admits("region", "west")

    def test_a_schema_without_tokens_keeps_its_anchor_layout(self):
        schema = artifacts.Interface(
            target="y",
            task="binary",
            numeric=(),
            categorical=("region",),
            dtypes={"region": "object"},
            categories={"region": ["east"]},
            classes=(0, 1),
        )
        assert not schema.admits("region", RARE[0])

    def test_the_reference_keeps_no_rare_level_and_still_counts_it(self):
        table = self.frame()
        plan = data.Blueprint(numeric=("amount",), categorical=("region",))
        baseline = reference.Baseline.build(
            table, plan, table["amount"], "score", {}
        )
        written = json.dumps(baseline.encode())
        for level in RARE:
            assert level not in written
        rebuilt = reference.Baseline.decode(json.loads(written))
        region = rebuilt.features["region"]
        assert region.rate(table["region"]) == 0.0
        assert region.psi(table["region"]) < 1e-9
        assert region.rate(pandas.Series(["west", RARE[1]])) == 0.5

    def test_the_mask_replaces_rare_levels_and_maps_them_again(self):
        table = self.frame()[["region"]]
        mask = anonymity.Mask().fit(table)
        out = mask.transform(table)
        assert set(out["region"]) == {"east", "north", *mask.hidden["region"]}
        assert len(mask.hidden["region"]) == len(RARE)
        again = mask.transform(pandas.DataFrame({"region": [RARE[1], "west"]}))
        assert again["region"].tolist() == [
            artifacts.Cloak(key=mask.salt).token(RARE[1]),
            "west",
        ]
        assert anonymity.Mask().fit(table).salt == mask.salt

    def test_a_fitted_pipeline_holds_no_rare_level_and_predicts_it_as_trained(
        self,
    ):
        table = self.frame()
        target = (table["region"] == RARE[1]) | (table["amount"] > 0.5)
        plan = data.Blueprint(numeric=("amount",), categorical=("region",))
        prep = preprocessing.Layout(plan=plan).build(data.Preprocessing())
        fitted = pipeline.Pipeline(
            [("prep", prep), ("model", LogisticRegression())]
        ).fit(table, target)
        dumped = pickle.dumps(fitted)
        for level in RARE:
            assert level.encode() not in dumped
        names = list(prep.get_feature_names_out())
        key = prep.named_transformers_["categorical"]["mask"].salt
        column = names.index(
            f"region_{artifacts.Cloak(key=key).token(RARE[1])}"
        )
        rows = pandas.DataFrame({"region": [RARE[1], "west"], "amount": 0.5})
        encoded = numpy.asarray(prep.transform(rows))
        assert encoded[:, column].tolist() == [1.0, 0.0]
        assert (
            fitted.predict_proba(rows)[0, 1] > fitted.predict_proba(rows)[1, 1]
        )
