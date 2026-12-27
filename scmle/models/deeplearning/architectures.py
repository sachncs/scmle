"""Experimental tabular network architectures, built lazily from PyTorch.

The transformer architecture in this module is an FT-Transformer over a
dense numeric tabular matrix. Its name does not imply text, image, audio,
video, or multimodal transformer support.
"""

import abc
import logging
from typing import Any
from typing import ClassVar

logger = logging.getLogger(__name__)

ENSEMBLE_MEMBERS = 8
ATTENTION_HEADS = 4


class Architecture(abc.ABC):
    """A way to turn a feature vector into class scores or a value.

    Subclasses are stateless; the estimator owns training. Defining a
    subclass with its own `name` registers one instance of it.

    Attributes:
        name: The name the `architecture` hyperparameter selects it by.
        registry: One instance of every architecture, by name.
    """

    name: ClassVar[str]
    registry: ClassVar[dict[str, "Architecture"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an instance of every subclass that names itself.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Architecture.registry[cls.name] = cls()

    @abc.abstractmethod
    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Creates an untrained `torch.nn.Module`.

        Args:
            torch: The imported torch module.
            inputs: Width of the input matrix.
            outputs: Number of output units.
            hidden_sizes: Layer widths.
            dropout: Dropout probability.

        Returns:
            The untrained network mapping `(rows, inputs)` to outputs.
        """


class Mlp(Architecture):
    """Fully connected layers with ReLU and dropout."""

    name = "mlp"

    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Stacks linear, ReLU and dropout layers.

        Args:
            torch: The imported torch module.
            inputs: Width of the input matrix.
            outputs: Number of output units.
            hidden_sizes: Layer widths.
            dropout: Dropout probability.

        Returns:
            A sequential network with one hidden layer per entry of
            `hidden_sizes`, ending in a linear layer of `outputs` units.
        """
        layers: list[Any] = []
        width = inputs
        for size in hidden_sizes:
            layers += [
                torch.nn.Linear(width, size),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            ]
            width = size
        layers.append(torch.nn.Linear(width, outputs))
        return torch.nn.Sequential(*layers)


class Residual(Architecture):
    """An input projection, residual blocks, then a linear head.

    Every block is `x + Dropout(Linear(ReLU(LayerNorm(x))))`; the width is
    the first entry of `hidden_sizes` and its length is the block count.
    """

    name = "residual"

    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Builds the residual network.

        Args:
            torch: The imported torch module.
            inputs: Width of the input matrix.
            outputs: Number of output units.
            hidden_sizes: The first entry is the block width; each non-zero
                entry adds one residual block.
            dropout: Dropout probability.

        Returns:
            A sequential network: input projection, residual blocks, layer norm
            and a linear head.
        """
        width = hidden_sizes[0]

        class Block(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """One pre-normalized residual block."""

            def __init__(self) -> None:
                super().__init__()
                self.norm = torch.nn.LayerNorm(width)
                self.linear = torch.nn.Linear(width, width)
                self.drop = torch.nn.Dropout(dropout)

            def forward(self, features: Any) -> Any:
                """Adds the transformed input back to itself.

                Args:
                    features: Tensor of shape `(rows, width)`.

                Returns:
                    Tensor of the same shape.
                """
                hidden = self.linear(torch.relu(self.norm(features)))
                return features + self.drop(hidden)

        blocks = [Block() for size in hidden_sizes if size]
        return torch.nn.Sequential(
            torch.nn.Linear(inputs, width),
            *blocks,
            torch.nn.LayerNorm(width),
            torch.nn.Linear(width, outputs),
        )


class Ensemble(Architecture):
    """A BatchEnsemble MLP in the spirit of TabM.

    Several sub-networks share one weight matrix per layer and differ only in
    cheap per-member scalings and biases, so an ensemble costs little more
    than a single MLP. The network returns one output per member and the
    estimator averages them.
    """

    name = "tabm"

    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Builds the shared-weight ensemble.

        Args:
            torch: The imported torch module.
            inputs: Width of the input matrix.
            outputs: Number of output units.
            hidden_sizes: Layer widths.
            dropout: Dropout probability.

        Returns:
            A network returning one output per ensemble member.
        """
        members = ENSEMBLE_MEMBERS
        affine = self.affine(torch)

        class Network(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """Repeats the input for every member and stacks the layers."""

            def __init__(self) -> None:
                super().__init__()
                layers: list[Any] = []
                width = inputs
                for size in hidden_sizes:
                    layers += [
                        affine(width, size),
                        torch.nn.ReLU(),
                        torch.nn.Dropout(dropout),
                    ]
                    width = size
                layers.append(affine(width, outputs))
                self.layers = torch.nn.Sequential(*layers)

            def forward(self, features: Any) -> Any:
                """Returns member outputs of shape (rows, members, outputs).

                Args:
                    features: Tensor of shape `(rows, inputs)`.

                Returns:
                    Tensor of shape `(rows, members, outputs)`.
                """
                repeated = features.unsqueeze(1).expand(-1, members, -1)
                return self.layers(repeated)

        return Network()

    @staticmethod
    def affine(torch: Any) -> Any:
        """Defines the shared-weight layer of the ensemble.

        Args:
            torch: The imported torch module.

        Returns:
            A layer class taking the input and output widths.
        """
        members = ENSEMBLE_MEMBERS

        class Affine(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """Shared weight with per-member input/output scales and bias."""

            def __init__(self, source: int, target: int) -> None:
                """Creates the shared weight and the per-member parameters.

                Args:
                    source: Input width of the layer.
                    target: Output width of the layer.
                """
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(source, target))
                torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)
                signs = torch.randint(0, 2, (members, source)) * 2 - 1
                self.in_scale = torch.nn.Parameter(signs.float())
                self.out_scale = torch.nn.Parameter(torch.ones(members, target))
                self.bias = torch.nn.Parameter(torch.zeros(members, target))

            def forward(self, features: Any) -> Any:
                """Applies the member-specific adaptation of the layer.

                Args:
                    features: Tensor of shape `(rows, members, source)`.

                Returns:
                    Tensor of shape `(rows, members, target)`.
                """
                return (
                    features * self.in_scale
                ) @ self.weight * self.out_scale + self.bias

        return Affine


class Transformer(Architecture):
    """An experimental tabular-only FT-Transformer.

    Each scalar feature is embedded as `value * weight + bias`, a learned
    classification token is prepended, a stack of pre-norm transformer
    encoder layers mixes the tokens, and the classification token feeds the
    output head. The first hidden size is the embedding width and the number
    of hidden sizes is the number of layers.
    """

    name = "ft_transformer"

    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Builds the tokenizer, encoder and head.

        Args:
            torch: The imported torch module.
            inputs: Number of numeric features, each embedded as one token.
            outputs: Number of output units.
            hidden_sizes: The first entry is the embedding width; the number of
                entries is the number of encoder layers.
            dropout: Dropout probability.

        Returns:
            A network mapping `(rows, inputs)` to `(rows, outputs)`.
        """
        width = hidden_sizes[0]
        heads = ATTENTION_HEADS if width % ATTENTION_HEADS == 0 else 1

        class Network(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """Feature tokenizer, transformer encoder and head."""

            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(inputs, width) * width**-0.5
                )
                self.bias = torch.nn.Parameter(torch.zeros(inputs, width))
                self.cls = torch.nn.Parameter(torch.zeros(1, 1, width))
                layer = torch.nn.TransformerEncoderLayer(
                    width,
                    heads,
                    dim_feedforward=2 * width,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = torch.nn.TransformerEncoder(
                    layer, len(hidden_sizes), enable_nested_tensor=False
                )
                self.head = torch.nn.Sequential(
                    torch.nn.LayerNorm(width),
                    torch.nn.ReLU(),
                    torch.nn.Linear(width, outputs),
                )

            def forward(self, features: Any) -> Any:
                """Scores each row from its classification token.

                Args:
                    features: Tensor of shape `(rows, inputs)`.

                Returns:
                    Tensor of shape `(rows, outputs)`.
                """
                tokens = features.unsqueeze(-1) * self.weight + self.bias
                cls = self.cls.expand(tokens.shape[0], -1, -1)
                encoded = self.encoder(torch.cat([cls, tokens], dim=1))
                return self.head(encoded[:, 0])

        return Network()


class Robust(Architecture):
    """An MLP with RealMLP-style numerics: learned scaling, smooth clipping.

    A learned per-feature scale feeds a smooth clip `x / sqrt(1 + (x/3)^2)`
    that tames outliers without hard truncation, followed by linear layers
    with parametric (PReLU) activations.
    """

    name = "robust_mlp"

    def build(
        self,
        torch: Any,
        inputs: int,
        outputs: int,
        hidden_sizes: tuple[int, ...],
        dropout: float,
    ) -> Any:
        """Builds the scaling, clipping and parametric-activation stack.

        Args:
            torch: The imported torch module.
            inputs: Width of the input matrix.
            outputs: Number of output units.
            hidden_sizes: Layer widths.
            dropout: Dropout probability.

        Returns:
            A sequential network of learned scaling, smooth clipping and linear
            layers with PReLU activations.
        """

        class Scaling(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """Learned per-feature scale."""

            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(inputs))

            def forward(self, features: Any) -> Any:
                """Multiplies each feature by its scale.

                Args:
                    features: Input tensor.

                Returns:
                    Tensor of the same shape as `features`.
                """
                return features * self.scale

        class Saturation(torch.nn.Module):  # type: ignore[misc]  # torch is imported lazily and passed in as Any
            """Soft saturation of large magnitudes."""

            def forward(self, features: Any) -> Any:
                """Maps R to (-3, 3) smoothly.

                Args:
                    features: Input tensor.

                Returns:
                    Tensor of the same shape with every value inside (-3, 3).
                """
                return features / torch.sqrt(1.0 + (features / 3.0) ** 2)

        layers: list[Any] = [Scaling(), Saturation()]
        width = inputs
        for size in hidden_sizes:
            layers += [
                torch.nn.Linear(width, size),
                torch.nn.PReLU(),
                torch.nn.Dropout(dropout),
            ]
            width = size
        layers.append(torch.nn.Linear(width, outputs))
        return torch.nn.Sequential(*layers)
