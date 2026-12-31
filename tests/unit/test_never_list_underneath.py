"""Never-list items 1 and 2: the checks that already existed stay in force."""

import pandas
import pytest

from scmle.assurance.custody import vault
from scmle.contracts import errors
from scmle.governance import registry


class TestNeverListUnderneath:
    """The never list underneath tests."""

    def test_the_champion_alias_does_not_move_without_a_signed_approval(
        self, tmp_path
    ):
        # Enforces website/src/pages/docs/operations.astro:206.
        store = registry.Registry(tmp_path / "registry")
        with pytest.raises(errors.ArtifactError):
            store.promote("model", 1)

    def test_a_sealed_set_opens_once_even_with_the_right_token(self):
        locked = vault.Vault(
            pandas.DataFrame({"a": [1.0]}), pandas.Series([1]), (0,)
        )
        try:
            locked.bind("b")
            locked.open(locked.mint(), "b")
            with pytest.raises(errors.LeakageError, match="already used"):
                locked.open(locked.token, "b")
        finally:
            locked.close()
