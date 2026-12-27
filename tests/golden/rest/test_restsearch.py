"""Golden tests for scmle.optimization.optimizers."""

from scmle.contracts import search
from scmle.optimization import optimizers
from tests.golden import extras

SPACE = search.Space(
    parameters=(
        search.Real(name="alpha", low=0.001, high=10.0, log=True),
        search.Real(name="ratio", low=0.0, high=1.0),
        search.Integer(name="depth", low=2, high=32, log=True),
        search.Integer(name="leaves", low=1, high=10),
        search.Choice(name="kind", choices=("a", "b", "c", "d", "e")),
    )
)


class Trial:
    """A stand-in Optuna trial that answers deterministically."""

    def __init__(self):
        self.asked = []

    def suggest_float(self, name, low, high, log=False):
        self.asked.append(["float", name, low, high, log])
        return (low + high) / 2

    def suggest_int(self, name, low, high, log=False):
        self.asked.append(["int", name, low, high, log])
        return low

    def suggest_categorical(self, name, choices):
        self.asked.append(["categorical", name, choices])
        return choices[-1]


class Unknown(search.Parameter):
    """A parameter type no suggestion is registered for."""

    def sample(self, rng):
        return None


class TestOptimizers:
    """Uniform, Grid, Parzen, suggest and instantiate."""

    def test_uniform(self, golden):
        optimizer = optimizers.Optimizer.create("random", SPACE, 7, True)
        asked = [optimizer.ask() for count in range(4)]
        for index, params in enumerate(asked):
            optimizer.tell(params, float(index))
        golden.check(
            {
                "type": type(optimizer).__name__,
                "asked": asked,
                "history": optimizer.history,
                "maximize": optimizer.maximize,
                "available": optimizers.Uniform.available(),
            }
        )

    def test_grid(self, golden):
        optimizer = optimizers.Optimizer.create("grid", SPACE, 3, False)
        first = [optimizer.ask() for count in range(5)]
        optimizer.tell(first[0], 1.0)
        golden.check(
            {
                "levels": [optimizers.Grid.levels(p) for p in SPACE.parameters],
                "size": len(optimizer.points),
                "first": first,
                "position": optimizer.position,
                "maximize": optimizer.maximize,
            }
        )

    def test_exhausted(self, golden):
        small = search.Space(
            parameters=(search.Choice(name="kind", choices=("x", "y")),)
        )
        optimizer = optimizers.Grid(small, 1)
        golden.check([optimizer.ask() for count in range(5)])

    def test_suggest(self, golden):
        trial = Trial()
        values = [optimizers.Parzen.suggest(p, trial) for p in SPACE.parameters]
        golden.check(
            {
                "values": values,
                "asked": trial.asked,
                "unknown": golden.attempt(
                    optimizers.Parzen.suggest, Unknown(name="u"), trial
                ),
                "draw": optimizers.Parzen.suggest(
                    search.Real(name="r", low=1.0, high=3.0), Trial()
                ),
                "count": optimizers.Parzen.suggest(
                    search.Integer(name="i", low=4, high=9), Trial()
                ),
                "choose": optimizers.Parzen.suggest(
                    search.Choice(name="c", choices=("p", "q")), Trial()
                ),
            }
        )

    def test_registry(self, golden):
        golden.check(
            {
                "names": sorted(optimizers.Optimizer.registry),
                "requires": {
                    name: list(cls.requires)
                    for name, cls in optimizers.Optimizer.registry.items()
                },
                "unknown": golden.attempt(
                    optimizers.Optimizer.create, "nope", SPACE, 0, True
                ),
            }
        )

    def parzen(self, golden):
        """Whether the Optuna optimizer is there, and what asking for it does."""
        return {
            "available": optimizers.Parzen.available(),
            "instantiate": golden.attempt(
                lambda: (
                    type(
                        optimizers.Optimizer.create("optuna", SPACE, 0, True)
                    ).__name__
                )
            ),
        }

    def test_parzen(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        golden.check(self.parzen(golden))

    def test_extra(self, golden, monkeypatch):
        extras.Extras.need("optimization")
        extras.Extras.hide(monkeypatch, keep=("optimization",))
        golden.check(self.parzen(golden))
