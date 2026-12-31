"""The model card's limitations and record, word for word."""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.evaluation.holistic import verdict
from scmle.governance import findings
from scmle.governance import model_card
from tests.unit.test_model_card import ModelCard


class TestMutationModelCard:
    """The mutation model card tests."""

    def test_the_fixed_limitations_are_stated_word_for_word(self) -> None:
        clear = dataclasses.replace(findings.Findings.empty(), blocked=False)
        assert model_card.Card.caveat(clear) == (
            "This machine-generated card requires human review before release.",
            (
                "Evaluation results describe the declared snapshot and split; "
                "they do not establish production-population performance."
            ),
            "Associational explanations are not causal claims.",
        )

    def test_the_release_limitations_are_stated_word_for_word(self) -> None:
        assert findings.Findings.empty().caveat() == (
            (
                "No holistic assessment was recorded, so the release status is "
                "unknown; treat the model as not approved for release."
            ),
        )
        blocked = dataclasses.replace(
            findings.Findings.empty(),
            blocked=True,
            rulings=(
                findings.Judgement(
                    gate="fairness",
                    status=verdict.Status.FAIL,
                    measured=verdict.Status.FAIL,
                    blocking=True,
                ),
                findings.Judgement(
                    gate="card",
                    status=verdict.Status.UNASSESSABLE,
                    measured=verdict.Status.UNASSESSABLE,
                    blocking=True,
                ),
                findings.Judgement(
                    gate="privacy",
                    status=verdict.Status.PASS,
                    measured=verdict.Status.PASS,
                    blocking=False,
                ),
            ),
        )
        assert blocked.caveat() == (
            (
                "The default release gates block this release (card, fairness); it "
                "is not approved until each blocking gate passes or is opted out "
                "with a stated reason."
            ),
        )

    def test_the_record_holds_every_field_under_its_name(self) -> None:
        card = ModelCard.build()
        record = card.encode()
        assert record == {
            "schema_version": 3,
            "model": "m",
            "version": "v1",
            "digests": {"model": "sha256:x"},
            "task": "binary_classification",
            "metric": "roc_auc",
            "dataset": "ds_1",
            "snapshot": "snap_1",
            "use": card.use,
            "excluded": list(model_card.EXCLUSIONS),
            "limitations": list(card.limitations),
            "features": ["amount"],
            "artifacts": list(model_card.ARTIFACTS),
            "support": "tabular_beta_library_inference",
            "review": "machine_generated_unreviewed",
            "generated": card.generated,
            "sections": {name: [] for name in findings.MEASURED},
            "coverage": [],
            "gates": {"blocked": None, "rulings": []},
            "waivers": {},
            "optouts": {},
            "reconciliation": None,
            "provenance": {
                "run": "run_1",
                "software": "1.0.0",
                "configuration": "sha256:c",
                "dataset": "ds_1",
                "snapshot": "snap_1",
                "data": "sha256:d",
                "source": None,
                "python": "3.14.0",
                "platform": "linux",
                "signed": False,
            },
            "reporting": card.reporting.encode(),
        }
        assert set(record["reporting"]) == {"datasheet", "reforms"}
        assert set(record) == {"schema_version", *model_card.KEYS}

    def test_a_blank_field_and_no_limitations_are_refused_word_for_word(
        self,
    ) -> None:
        card = ModelCard.build()
        with pytest.raises(
            errors.InputError, match=r"^model must not be empty$"
        ):
            dataclasses.replace(card, model=" ")
        with pytest.raises(
            errors.InputError, match=r"^limitations must not be empty$"
        ):
            dataclasses.replace(card, limitations=())
