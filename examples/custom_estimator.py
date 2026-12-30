"""Plug your own scikit-learn estimator into the search.

The class must be importable at module level so trial worker processes can
load it; `register_estimator` is the whole integration. Any estimator with
`fit` / `predict` (and `predict_proba` for probabilities) works, including
your own subclass.
"""

import logging

import numpy
import pandas
from sklearn import naive_bayes

import scmle.api.project
import scmle.models.custom

LOGGER = logging.getLogger(__name__)


def make_dataset(rows: int = 500) -> pandas.DataFrame:
    """Builds a small binary-classification dataset."""
    rng = numpy.random.default_rng(5)
    frame = pandas.DataFrame(
        {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
    )
    noise = rng.normal(scale=0.5, size=rows)
    frame["y"] = (frame.a - frame.b + noise > 0).astype(int)
    return frame


def main() -> None:
    """Registers the estimator and finds it in the leaderboard."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    scmle.models.custom.Registration(
        name="gaussian_nb",
        classifier=naive_bayes.GaussianNB,
        cost=1,  # budgets under 300 s only search cheap models
    ).register(replace=True)
    result = scmle.api.project.Project(
        data=make_dataset(), target="y", metric="roc_auc", budget=60
    ).run()
    board = result.leaderboard()
    LOGGER.info("\n%s", board[board.model == "gaussian_nb"])


if __name__ == "__main__":
    main()
