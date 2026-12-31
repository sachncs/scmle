"""The coverage claim's documents, key for key, and its floor."""

import numpy
import pandas

from scmle.assurance import coverage_confirm
from scmle.assurance.ledger import confirm
from tests.unit.test_coverage_confirm import Band

CHOICE = coverage_confirm.Choice(
    method="residual", level=0.9, tolerance=0.1, alpha=0.05
)


class TestMutationCoverageConfirm:
    """The mutation coverage confirm tests."""

    @staticmethod
    def released() -> tuple[pandas.DataFrame, pandas.Series]:
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame({"x": rng.normal(size=50)})
        return features, features["x"] + rng.uniform(-1.0, 1.0, 50)

    def test_the_registration_names_the_floor_below_the_level(self) -> None:
        found = CHOICE.registration("a" * 64)
        assert found.statement == (
            "the residual interval or set at level 0.9 covers at least 0.8 of "
            "the rows of C"
        )

    def test_the_prefreeze_keeps_the_choice_under_lower_case_keys(self) -> None:
        found = CHOICE.prefreeze("a" * 64)
        assert found["primary"] == CHOICE.encode()
        assert set(found) == {"coverage_claim_sha256", "primary", "rule"}

    def test_no_rows_have_a_lower_limit_of_zero(self) -> None:
        found = CHOICE.decide(0, 0)
        assert found["one_sided_lower_limit"] == 0.0
        assert found["coverage"] is None

    def test_the_not_evaluated_document_word_for_word(self) -> None:
        assert coverage_confirm.Confirmation.abstain("no rows") == {
            "schema_version": 1,
            "claim_id": "coverage_nominal",
            "status": confirm.NOT_EVALUATED,
            "reasons": ["no rows"],
        }

    def test_held_reads_numeric_text_as_numbers(self) -> None:
        features = pandas.DataFrame({"x": [0.0, 0.0]})
        inside = CHOICE.held(Band(), features, ["0.5", "3"])
        assert inside.tolist() == [True, False]

    def test_the_document_describes_every_method_at_the_four_levels(
        self,
    ) -> None:
        features, target = self.released()
        found = coverage_confirm.Confirmation(
            bundle=Band(), choice=CHOICE, digest="c" * 64
        ).assess(features, target)
        assert found["schema_version"] == 1
        described = found["described_on_the_same_rows"]
        assert set(described) == {"note", "methods", "exchangeability"}
        methods = described["methods"]
        assert methods
        for levels in methods.values():
            assert list(levels) == ["0.5", "0.8", "0.9", "0.95"]
