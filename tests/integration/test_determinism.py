"""Two clean runs on identical input name the same stage product digests.

The kill -9 evidence compared the stage records of clean runs and found
the planning, training, selection, final-evaluation and package products
digesting differently each time, so a resumed run could not tell an
unchanged input from a changed one. Every stage's product digest is
compared here; none is left out.
"""

import json

import pytest
import support

from scmle.contracts import signing
from scmle.pipeline import archive

BUDGET = 3600
"""Seconds of time budget; far above what this 500-row project takes, so
no budget-driven skip (whose reason quotes the seconds left) depends on how
loaded the host is."""


def digests(directory):
    found = {}
    for path in sorted(directory.rglob(f"{archive.FOLDER}/*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        found[body["stage"]] = body["product"]
    return found


@pytest.mark.xfail(
    strict=True,
    reason="open: TrainStage and SelectStage differ only by each trial's "
    "measured `fit` duration, which Trial (scmle/contracts/experiments.py) "
    "stores under a name `products.untimed` cannot tell from fold indices",
)
def test_two_clean_runs_give_equal_product_digests(
    binary_frame, monkeypatch, tmp_path
):
    monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
    monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)
    runs = []
    for name in ("first", "second"):
        support.make_project(
            binary_frame, "y", budget=BUDGET, directory=tmp_path / name
        ).run()
        runs.append(digests(tmp_path / name))
    first, second = runs
    assert first
    assert set(first) == set(second)
    differing = sorted(
        stage for stage in first if first[stage] != second[stage]
    )
    assert differing == []
    assert all(isinstance(value, str) for value in first.values())
