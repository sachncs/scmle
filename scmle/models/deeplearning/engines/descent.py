"""Optimizer updates: the batch plan, the learning rate and one epoch."""

import abc
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.models.deeplearning import contracts
from scmle.models.deeplearning.engines.network import Network
from scmle.models.deeplearning.engines.network import Plan
import scmle.models.deeplearning.training

logger = logging.getLogger(__name__)


class Optimizer(abc.ABC):
    """A torch optimizer the `optimizer` hyperparameter selects by name.

    Defining a subclass with its own `name` registers one instance of it.

    Attributes:
        name: The name the `optimizer` hyperparameter selects it by.
        full: Whether it takes full-batch second-order steps.
        registry: One instance of every optimizer, by name, in the order
            they are defined.
    """

    name: ClassVar[str]
    full: ClassVar[bool] = False
    registry: ClassVar[dict[str, "Optimizer"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an instance of every subclass that names itself.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Optimizer.registry[cls.name] = cls()

    @classmethod
    def pick(cls, name: str) -> "Optimizer":
        """The optimizer called `name`, or Adam for an unknown name.

        Args:
            name: The `optimizer` hyperparameter.

        Returns:
            The registered optimizer.
        """
        return cls.registry.get(name, cls.registry["adam"])

    @abc.abstractmethod
    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:
        """Creates the torch optimizer.

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: The engine whose rate, decay and momentum apply.

        Returns:
            The torch optimizer.
        """


class Adam(Optimizer):
    """Adam with L2 weight decay."""

    name = "adam"

    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:
        """Creates `torch.optim.Adam`.

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: The engine whose rate and decay apply.

        Returns:
            The torch optimizer.
        """
        return torch.optim.Adam(
            parameters,
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )


class Adamw(Optimizer):
    """Adam with decoupled weight decay."""

    name = "adamw"

    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:
        """Creates `torch.optim.AdamW`.

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: The engine whose rate and decay apply.

        Returns:
            The torch optimizer.
        """
        return torch.optim.AdamW(
            parameters,
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )


class Sgd(Optimizer):
    """Stochastic gradient descent, Nesterov when momentum is positive."""

    name = "sgd"

    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:
        """Creates `torch.optim.SGD`.

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: The engine whose rate, momentum and decay apply.

        Returns:
            The torch optimizer.
        """
        return torch.optim.SGD(
            parameters,
            lr=settings.learning_rate,
            momentum=settings.momentum,
            nesterov=settings.momentum > 0,
            weight_decay=settings.weight_decay,
        )


class Rmsprop(Optimizer):
    """RMSprop with L2 weight decay."""

    name = "rmsprop"

    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:
        """Creates `torch.optim.RMSprop`.

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: The engine whose rate and decay apply.

        Returns:
            The torch optimizer.
        """
        return torch.optim.RMSprop(
            parameters,
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )


class Lbfgs(Optimizer):
    """Full-batch L-BFGS with a strong Wolfe line search."""

    name = "lbfgs"
    full = True

    def build(self, torch: Any, parameters: Any, settings: "Descent") -> Any:  # noqa: ARG002 -- Optimizer.build interface
        """Creates `torch.optim.LBFGS` (it uses no rate or decay setting).

        Args:
            torch: The imported torch module.
            parameters: The parameters to optimise.
            settings: Not used: L-BFGS takes unit steps.

        Returns:
            The torch optimizer.
        """
        return torch.optim.LBFGS(
            parameters, lr=1.0, max_iter=20, line_search_fn="strong_wolfe"
        )


class Descent(Network):
    """Cuts epochs into optimizer updates and runs one epoch of them."""

    def apportion(self, rows: int) -> Plan:
        """Works out how the epochs are cut into optimizer updates.

        Args:
            rows: Number of rows used for training.

        Returns:
            The batch size, accumulation count and step counts. L-BFGS uses
            one full batch and no accumulation.
        """
        full = Optimizer.pick(self.optimizer).full
        size = (
            rows
            if full
            else scmle.models.deeplearning.training.Batching(
                setting=self.batch_size
            ).size(rows)
        )
        accumulate = 1 if full else self.accumulation_steps
        batches = max(math.ceil(rows / size), 1)
        updates = max(math.ceil(batches / accumulate), 1)
        return Plan(
            rows=size,
            order=full,
            accumulate=accumulate,
            updates=updates,
            steps=updates * self.epochs,
            warmup=updates * self.warmup_epochs,
        )

    def prepare(
        self, features: Any, target: Any, sample_weight: Any
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Converts the inputs to float32 matrix, encoded target and weights.

        Args:
            features: Numeric matrix.
            target: Labels or values.
            sample_weight: Optional per-row weights.

        Returns:
            The dense matrix, the encoded target and the row weights, which
            combine the estimator's own weights with `sample_weight`.
        """
        matrix = contracts.Boundary.dense(features)
        encoded = self.vectorize(target)
        weights = self.weighting(encoded)
        if sample_weight is not None:
            weights = weights * numpy.asarray(
                sample_weight, dtype=numpy.float32
            )
        return matrix, encoded, weights

    def adjust(self, optimizer: Any, step: int, plan: Plan) -> None:
        """Applies the scheduled learning rate to every parameter group.

        Args:
            optimizer: The torch optimizer.
            step: Optimizer updates taken so far.
            plan: The run's update plan.
        """
        rate = scmle.models.deeplearning.training.Schedule.pick(
            kind=self.schedule,
            base=self.learning_rate,
            warmup=plan.warmup,
            total=plan.steps,
        ).rate(step)
        for group in optimizer.param_groups:
            group["lr"] = rate

    def train(
        self,
        torch: Any,
        network: Any,
        optimizer: Any,
        tensors: dict[str, Any],
        monitor: scmle.models.deeplearning.training.Monitor,
        plan: Plan,
        batches: tuple[Any, int],
    ) -> tuple[float, bool, int]:
        """Runs one pass over the shuffled training rows.

        Args:
            torch: The imported torch module.
            network: The network being trained.
            optimizer: The torch optimizer.
            tensors: Device tensors `x`, `y` and `w` (inputs, targets, weights).
            monitor: Records losses and gradient norms for the report.
            plan: The run's update plan.
            batches: The shuffled training row indices on the device, and the
                number of optimizer updates taken before this epoch.

        Returns:
            The summed update losses of the epoch, whether training is still
            healthy (False when the monitor saw a divergence) and the number
            of updates taken so far.
        """
        shuffled, step = batches
        total, alive = 0.0, True
        pending, running = 0, 0.0
        for start in range(0, len(shuffled), plan.rows):
            batch = shuffled[start : start + plan.rows]
            if plan.order:
                value, norm = self.lbfgs(
                    torch, network, optimizer, tensors, batch
                )
                alive = monitor.step(value, norm, None)
                if not alive:
                    break
                total += value
                step += 1
                continue
            if pending == 0:
                self.adjust(optimizer, step, plan)
                optimizer.zero_grad()
            loss = self.weigh(torch, network, tensors, batch)
            (loss / plan.accumulate).backward()
            running += float(loss.detach())
            pending += 1
            last = start + plan.rows >= len(shuffled)
            if pending < plan.accumulate and not last:
                continue
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    network.parameters(), self.max_grad_norm or math.inf
                )
            )
            value = running / pending
            alive = monitor.step(value, norm, self.max_grad_norm)
            if not alive:
                break
            optimizer.step()
            total += value
            step += 1
            pending, running = 0, 0.0
        return total, alive, step

    losses: tuple[str, ...] = ("default",)

    def vet(self) -> None:
        """Rejects unknown optimizers and losses before any work is done.

        Raises:
            ConfigError: For an unknown optimizer, a loss the task does not
                have, or a non-positive accumulation count.
        """
        if self.optimizer not in Optimizer.registry:
            raise errors.ConfigError(
                f"unknown optimizer '{self.optimizer}'; use one of "
                f"{list(Optimizer.registry)}"
            )
        if self.loss not in self.losses:
            raise errors.ConfigError(
                f"unknown loss '{self.loss}' for this task; use one of "
                f"{list(self.losses)}"
            )
        if self.accumulation_steps < 1:
            raise errors.ConfigError("accumulation_steps must be at least 1")

    def instantiate(self, torch: Any, network: Any) -> Any:
        """Creates the configured optimizer for the network's parameters.

        Args:
            torch: The imported torch module.
            network: The network whose parameters are optimised.

        Returns:
            The torch optimizer; Adam for any unrecognised name.
        """
        return Optimizer.pick(self.optimizer).build(
            torch, network.parameters(), self
        )

    def lbfgs(
        self,
        torch: Any,
        network: Any,
        optimizer: Any,
        tensors: dict[str, Any],
        batch: Any,
    ) -> tuple[float, float]:
        """Runs one L-BFGS step; returns the starting loss and gradient norm.

        Args:
            torch: The imported torch module.
            network: The network being trained.
            optimizer: The L-BFGS optimizer.
            tensors: Device tensors `x`, `y` and `w` (inputs, targets, weights).
            batch: Indices of the rows to use (all training rows).

        Returns:
            The loss at the start of the step (the first closure evaluation)
            and the norm of the gradients left after it, without clipping.
        """

        def closure() -> Any:
            optimizer.zero_grad()
            loss = self.weigh(torch, network, tensors, batch)
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        norm = float(
            torch.nn.utils.clip_grad_norm_(network.parameters(), math.inf)
        )
        return float(loss.detach()), norm
