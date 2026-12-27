"""The built-in scikit-learn adapter instances (`classical.Learner`).

Each model that only declares data is one configured instance of a
`classical` class; `BUILTIN_ADAPTERS` registers them in order.
"""

import logging

from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import neural_network
from sklearn import svm
from sklearn import tree

from scmle.contracts import models
from scmle.contracts import search
from scmle.models.sklearn import classical
from scmle.models.sklearn import trees

logger = logging.getLogger(__name__)


TREE_ENSEMBLE_SPACE = search.Space(
    (
        search.Integer("n_estimators", 50, 300),
        search.Integer("max_depth", 3, 25),
        search.Integer("min_samples_leaf", 1, 20, log=True),
        search.Choice("max_features", ("sqrt", 0.5, 1.0)),
    )
)

LOGISTIC_REGRESSION = classical.Learner(
    name="logistic_regression",
    family="linear",
    capabilities=models.Capabilities(
        classical.CLASSIFICATION, sparse=True, scaling=True, factor=2.0
    ),
    classifier=linear_model.LogisticRegression,
    fixed={"max_iter": 1000},
    search_space=search.Space((search.Real("C", 1e-3, 1e2, log=True),)),
)

RIDGE = classical.Learner(
    name="ridge",
    family="linear",
    capabilities=models.Capabilities(
        classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        factor=2.0,
    ),
    regressor=linear_model.Ridge,
    search_space=search.Space((search.Real("alpha", 1e-3, 1e3, log=True),)),
)

SGD_LOGISTIC = classical.Learner(
    name="sgd_logistic",
    family="linear",
    capabilities=models.Capabilities(
        classical.CLASSIFICATION,
        sparse=True,
        scaling=True,
        incremental=True,
        streaming=True,
        factor=1.5,
    ),
    classifier=linear_model.SGDClassifier,
    fixed={"loss": "log_loss", "max_iter": 50, "tol": 1e-4},
    search_space=search.Space((search.Real("alpha", 1e-7, 1e-1, log=True),)),
)

SGD_REGRESSION = classical.Learner(
    name="sgd_regression",
    family="linear",
    capabilities=models.Capabilities(
        classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        incremental=True,
        streaming=True,
        factor=1.5,
    ),
    regressor=linear_model.SGDRegressor,
    fixed={"max_iter": 50, "tol": 1e-4},
    search_space=search.Space((search.Real("alpha", 1e-7, 1e-1, log=True),)),
)

ELASTIC_NET = classical.Learner(
    name="elastic_net",
    family="linear",
    capabilities=models.Capabilities(
        classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        cost=2,
        factor=2.0,
    ),
    regressor=linear_model.ElasticNet,
    fixed={"alpha": 0.1, "max_iter": 5000},
    search_space=search.Space(
        (
            search.Real("alpha", 1e-3, 10.0, log=True),
            search.Real("l1_ratio", 0.05, 0.95),
        )
    ),
)

DECISION_TREE = classical.Learner(
    name="decision_tree",
    family="tree",
    capabilities=models.Capabilities(
        classical.ALL_TASKS, missing=True, factor=2.0
    ),
    classifier=trees.Tree,
    regressor=tree.DecisionTreeRegressor,
    search_space=search.Space(
        (
            search.Integer("max_depth", 2, 20),
            search.Integer("min_samples_leaf", 1, 30, log=True),
        )
    ),
)

RANDOM_FOREST = classical.Learner(
    name="random_forest",
    family="tree",
    capabilities=models.Capabilities(classical.ALL_TASKS, cost=3, factor=6.0),
    classifier=trees.Forest,
    regressor=ensemble.RandomForestRegressor,
    search_space=TREE_ENSEMBLE_SPACE,
)

EXTRA_TREES = classical.Learner(
    name="extra_trees",
    family="tree",
    capabilities=models.Capabilities(classical.ALL_TASKS, cost=3, factor=6.0),
    classifier=trees.Extra,
    regressor=ensemble.ExtraTreesRegressor,
    search_space=TREE_ENSEMBLE_SPACE,
)

HIST_GRADIENT_BOOSTING = classical.Histogram(
    name="hist_gradient_boosting",
    family="boosting",
    capabilities=models.Capabilities(
        classical.ALL_TASKS,
        missing=True,
        categorical=True,
        early_stopping=True,
        cost=3,
        factor=3.0,
    ),
    classifier=classical.Boosted,
    regressor=ensemble.HistGradientBoostingRegressor,
    fixed=classical.STOPPING,
    monotonic_param="monotonic_cst",
    search_space=search.Space(
        (
            search.Real("learning_rate", 0.02, 0.3, log=True),
            search.Integer("max_leaf_nodes", 8, 64),
            search.Integer("min_samples_leaf", 5, 50),
            search.Real("l2_regularization", 1e-4, 1.0, log=True),
        )
    ),
)

SUPPORT_VECTOR = classical.Svm(
    name="svm",
    family="kernel",
    capabilities=models.Capabilities(
        classical.ALL_TASKS,
        sparse=True,
        scaling=True,
        scale=20_000,
        cost=4,
        factor=4.0,
    ),
    classifier=svm.SVC,
    regressor=svm.SVR,
    search_space=search.Space(
        (
            search.Real("C", 1e-2, 1e2, log=True),
            search.Real("gamma", 1e-4, 1.0, log=True),
        )
    ),
)

KNN = classical.Learner(
    name="knn",
    family="neighbors",
    capabilities=models.Capabilities(
        classical.ALL_TASKS,
        sparse=True,
        scaling=True,
        scale=50_000,
        cost=2,
        factor=3.0,
    ),
    classifier=neighbors.KNeighborsClassifier,
    regressor=neighbors.KNeighborsRegressor,
    search_space=search.Space(
        (
            search.Integer("n_neighbors", 3, 50),
            search.Choice("weights", ("uniform", "distance")),
        )
    ),
)

# Multi-layer perceptron: the deep-learning family plugin. Deep architectures
# register exactly like this: a `Model` with declared capabilities and a
# search space. Larger frameworks (PyTorch, Keras) plug in through the same
# contract and the `scmle.models` entry point.
NEURAL_NETWORK = classical.Learner(
    name="neural_network",
    family="neural",
    capabilities=models.Capabilities(
        classical.ALL_TASKS,
        scaling=True,
        early_stopping=True,
        scale=200_000,
        cost=4,
        factor=4.0,
    ),
    classifier=neural_network.MLPClassifier,
    regressor=neural_network.MLPRegressor,
    fixed={
        "max_iter": 300,
        "early_stopping": True,
        "n_iter_no_change": 10,
    },
    search_space=search.Space(
        (
            search.Choice(
                "hidden_layer_sizes", ((32,), (64,), (64, 32), (128, 64))
            ),
            search.Real("alpha", 1e-5, 1e-1, log=True),
            search.Real("learning_rate_init", 1e-4, 1e-2, log=True),
        )
    ),
)

BUILTIN_ADAPTERS: tuple[models.Model, ...] = (
    classical.Dummy(),
    LOGISTIC_REGRESSION,
    RIDGE,
    SGD_LOGISTIC,
    SGD_REGRESSION,
    ELASTIC_NET,
    DECISION_TREE,
    RANDOM_FOREST,
    EXTRA_TREES,
    HIST_GRADIENT_BOOSTING,
    SUPPORT_VECTOR,
    KNN,
    NEURAL_NETWORK,
)
"""Built-in adapter instances, in registration order."""
