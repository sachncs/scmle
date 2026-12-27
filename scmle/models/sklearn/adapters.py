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
    parameters=(
        search.Integer(name="n_estimators", low=50, high=300),
        search.Integer(name="max_depth", low=3, high=25),
        search.Integer(name="min_samples_leaf", low=1, high=20, log=True),
        search.Choice(name="max_features", choices=("sqrt", 0.5, 1.0)),
    )
)

LOGISTIC_REGRESSION = classical.Learner(
    name="logistic_regression",
    family="linear",
    capabilities=models.Capabilities(
        tasks=classical.CLASSIFICATION, sparse=True, scaling=True, factor=2.0
    ),
    classifier=linear_model.LogisticRegression,
    fixed={"max_iter": 1000},
    space=search.Space(
        parameters=(search.Real(name="C", low=1e-3, high=1e2, log=True),)
    ),
)

RIDGE = classical.Learner(
    name="ridge",
    family="linear",
    capabilities=models.Capabilities(
        tasks=classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        factor=2.0,
    ),
    regressor=linear_model.Ridge,
    space=search.Space(
        parameters=(search.Real(name="alpha", low=1e-3, high=1e3, log=True),)
    ),
)

SGD_LOGISTIC = classical.Learner(
    name="sgd_logistic",
    family="linear",
    capabilities=models.Capabilities(
        tasks=classical.CLASSIFICATION,
        sparse=True,
        scaling=True,
        incremental=True,
        streaming=True,
        factor=1.5,
    ),
    classifier=linear_model.SGDClassifier,
    fixed={"loss": "log_loss", "max_iter": 50, "tol": 1e-4},
    space=search.Space(
        parameters=(search.Real(name="alpha", low=1e-7, high=1e-1, log=True),)
    ),
)

SGD_REGRESSION = classical.Learner(
    name="sgd_regression",
    family="linear",
    capabilities=models.Capabilities(
        tasks=classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        incremental=True,
        streaming=True,
        factor=1.5,
    ),
    regressor=linear_model.SGDRegressor,
    fixed={"max_iter": 50, "tol": 1e-4},
    space=search.Space(
        parameters=(search.Real(name="alpha", low=1e-7, high=1e-1, log=True),)
    ),
)

ELASTIC_NET = classical.Learner(
    name="elastic_net",
    family="linear",
    capabilities=models.Capabilities(
        tasks=classical.REGRESSION_ONLY,
        sparse=True,
        scaling=True,
        cost=2,
        factor=2.0,
    ),
    regressor=linear_model.ElasticNet,
    fixed={"alpha": 0.1, "max_iter": 5000},
    space=search.Space(
        parameters=(
            search.Real(name="alpha", low=1e-3, high=10.0, log=True),
            search.Real(name="l1_ratio", low=0.05, high=0.95),
        )
    ),
)

DECISION_TREE = classical.Learner(
    name="decision_tree",
    family="tree",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS, missing=True, factor=2.0
    ),
    classifier=trees.Tree,
    regressor=tree.DecisionTreeRegressor,
    space=search.Space(
        parameters=(
            search.Integer(name="max_depth", low=2, high=20),
            search.Integer(name="min_samples_leaf", low=1, high=30, log=True),
        )
    ),
)

RANDOM_FOREST = classical.Learner(
    name="random_forest",
    family="tree",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS, cost=3, factor=6.0
    ),
    classifier=trees.Forest,
    regressor=ensemble.RandomForestRegressor,
    space=TREE_ENSEMBLE_SPACE,
)

EXTRA_TREES = classical.Learner(
    name="extra_trees",
    family="tree",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS, cost=3, factor=6.0
    ),
    classifier=trees.Extra,
    regressor=ensemble.ExtraTreesRegressor,
    space=TREE_ENSEMBLE_SPACE,
)

HIST_GRADIENT_BOOSTING = classical.Histogram(
    name="hist_gradient_boosting",
    family="boosting",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS,
        missing=True,
        categorical=True,
        early_stopping=True,
        cost=3,
        factor=3.0,
    ),
    classifier=classical.Boosted,
    regressor=ensemble.HistGradientBoostingRegressor,
    fixed=classical.STOPPING,
    param="monotonic_cst",
    space=search.Space(
        parameters=(
            search.Real(name="learning_rate", low=0.02, high=0.3, log=True),
            search.Integer(name="max_leaf_nodes", low=8, high=64),
            search.Integer(name="min_samples_leaf", low=5, high=50),
            search.Real(name="l2_regularization", low=1e-4, high=1.0, log=True),
        )
    ),
)

SUPPORT_VECTOR = classical.Svm(
    name="svm",
    family="kernel",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS,
        sparse=True,
        scaling=True,
        scale=20_000,
        cost=4,
        factor=4.0,
    ),
    classifier=svm.SVC,
    regressor=svm.SVR,
    space=search.Space(
        parameters=(
            search.Real(name="C", low=1e-2, high=1e2, log=True),
            search.Real(name="gamma", low=1e-4, high=1.0, log=True),
        )
    ),
)

KNN = classical.Learner(
    name="knn",
    family="neighbors",
    capabilities=models.Capabilities(
        tasks=classical.ALL_TASKS,
        sparse=True,
        scaling=True,
        scale=50_000,
        cost=2,
        factor=3.0,
    ),
    classifier=neighbors.KNeighborsClassifier,
    regressor=neighbors.KNeighborsRegressor,
    space=search.Space(
        parameters=(
            search.Integer(name="n_neighbors", low=3, high=50),
            search.Choice(name="weights", choices=("uniform", "distance")),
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
        tasks=classical.ALL_TASKS,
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
    space=search.Space(
        parameters=(
            search.Choice(
                name="hidden_layer_sizes",
                choices=((32,), (64,), (64, 32), (128, 64)),
            ),
            search.Real(name="alpha", low=1e-5, high=1e-1, log=True),
            search.Real(
                name="learning_rate_init", low=1e-4, high=1e-2, log=True
            ),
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
