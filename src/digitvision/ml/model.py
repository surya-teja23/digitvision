"""Neural network architectures for handwritten digit recognition."""

from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from digitvision.ml.config import INPUT_SHAPE, NUM_CLASSES


class MNISTCNN(nn.Module):
    """Configurable convolutional neural network for digit classification.

    The network consists of convolutional feature extraction blocks followed
    by a fully connected classifier. Each convolutional block contains one
    or more convolutional layers, optional batch normalization, ReLU
    activations and a pooling layer.

    The classifier contains optional hidden layers with ReLU activations
    and dropout regularization, followed by an output layer that produces
    unnormalized class logits.

    Args:
        input_shape: Input image shape as (channels, height, width).
        out_channels: Number of output channels in each convolutional block.
        conv_kernel_sizes: Convolution kernel size shared across all blocks
            or specified individually for each block.
        paddings: Convolution padding shared across all blocks or specified
            individually for each block.
        pool_kernel_sizes: Pooling kernel size shared across all blocks
            or specified individually for each block.
        pool_strides: Pooling stride shared across all blocks or specified
            individually for each block.
        hidden_dims: Number of neurons in each classifier hidden layer.
            An empty sequence creates a linear classifier.
        dropout: Dropout probability applied after each classifier hidden
            layer activation. A value of zero disables dropout.
        num_classes: Number of output classes.
        batch_norm: Whether to apply batch normalization after each
            convolution and before its activation.
        convs_per_block: Number of convolutional layers shared across all
            blocks or specified individually for each block.
        pooling: Pooling operation used in all convolutional blocks.
            Supported values are "max" and "avg".
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int] = INPUT_SHAPE,
        out_channels: Sequence[int] = (32, 64),
        conv_kernel_sizes: int | Sequence[int] = 3,
        paddings: int | Sequence[int] = 1,
        pool_kernel_sizes: int | Sequence[int] = 2,
        pool_strides: int | Sequence[int] = 2,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.25,
        num_classes: int = NUM_CLASSES,
        batch_norm: bool = False,
        convs_per_block: int | Sequence[int] = 1,
        pooling: Literal["max", "avg"] = "max",
    ):
        super().__init__()

        if len(input_shape) != 3:
            raise ValueError("input_shape must contain three dimensions.")

        if any(dimension <= 0 for dimension in input_shape):
            raise ValueError("All input_shape dimensions must be positive.")

        if not out_channels:
            raise ValueError("out_channels must contain at least one value.")

        if any(channels <= 0 for channels in out_channels):
            raise ValueError("All out_channels values must be positive.")

        if any(dimension <= 0 for dimension in hidden_dims):
            raise ValueError("All hidden_dims values must be positive.")

        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        num_blocks = len(out_channels)

        conv_kernel_sizes = self._normalize_param(
            conv_kernel_sizes,
            num_blocks,
            "conv_kernel_sizes",
        )

        paddings = self._normalize_param(
            paddings,
            num_blocks,
            "paddings",
        )

        pool_kernel_sizes = self._normalize_param(
            pool_kernel_sizes,
            num_blocks,
            "pool_kernel_sizes",
        )

        pool_strides = self._normalize_param(
            pool_strides,
            num_blocks,
            "pool_strides",
        )

        convs_per_block = self._normalize_param(
            convs_per_block, num_blocks, "convs_per_block"
        )

        if any(size <= 0 for size in conv_kernel_sizes):
            raise ValueError("All conv_kernel_sizes must be positive.")

        if any(padding < 0 for padding in paddings):
            raise ValueError("All paddings must be non-negative.")

        if any(size <= 0 for size in pool_kernel_sizes):
            raise ValueError("All pool_kernel_sizes must be positive.")

        if any(stride <= 0 for stride in pool_strides):
            raise ValueError("All pool_strides must be positive.")

        if any(count <= 0 for count in convs_per_block):
            raise ValueError("All convs_per_block must be positive.")

        pooling_layers = {
            "max": nn.MaxPool2d,
            "avg": nn.AvgPool2d,
        }

        if pooling not in pooling_layers:
            raise ValueError(
                f"Unsupported pooling type: {pooling!r}. Expected 'max' or 'avg'."
            )

        pooling_layer = pooling_layers[pooling]

        if any(n < 1 for n in convs_per_block):
            raise ValueError(
                "Each convolutional block must contain at least one convolution."
            )

        # Convolutional feature extractor
        conv_layers: list[nn.Module] = []
        in_channels, _, _ = input_shape

        for c_out, k, p, pk, ps, n_convs in zip(
            out_channels,
            conv_kernel_sizes,
            paddings,
            pool_kernel_sizes,
            pool_strides,
            convs_per_block,
            strict=True,
        ):
            for _ in range(n_convs):
                conv_layers.append(
                    nn.Conv2d(
                        in_channels,
                        c_out,
                        kernel_size=k,
                        padding=p,
                    )
                )

                if batch_norm:
                    conv_layers.append(nn.BatchNorm2d(c_out))

                conv_layers.append(nn.ReLU())

                in_channels = c_out

            conv_layers.append(
                pooling_layer(
                    kernel_size=pk,
                    stride=ps,
                ),
            )

        self.features = nn.Sequential(*conv_layers)

        # Fully connected classifier
        linear_layers: list[nn.Module] = []
        prev_dim = self._get_flattened_dim(input_shape)

        for hidden_dim in hidden_dims:
            linear_layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )

            if dropout > 0.0:
                linear_layers.append(nn.Dropout(p=dropout))

            prev_dim = hidden_dim

        linear_layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            *linear_layers,
        )

    @staticmethod
    def _normalize_param(
        param: int | Sequence[int],
        length: int,
        name: str,
    ) -> tuple[int, ...]:
        """Normalize a scalar or sequence into a per-block configuration.

        Args:
            param: Shared integer value or sequence of per-block values.
            length: Expected number of values.
            name: Parameter name used in validation error messages.

        Returns:
            Tuple containing one value for each convolutional block.

        Raises:
            ValueError: If the sequence length does not match the
                expected number of blocks.
        """
        if isinstance(param, int):
            return (param,) * length

        if len(param) != length:
            raise ValueError(
                f"{name} must have length {length} "
                f"to match out_channels, got {len(param)}."
            )

        return tuple(param)

    @torch.no_grad()
    def _get_flattened_dim(
        self,
        input_shape: tuple[int, int, int],
    ) -> int:
        """Calculate the flattened feature dimension using a dummy input.

        Temporarily switches the feature extractor to evaluation mode
        to avoid modifying batch normalization running statistics.

        Args:
            input_shape: Input image shape as (channels, height, width).

        Returns:
            Number of flattened features per input image.
        """
        was_training = self.features.training
        parameter = next(self.features.parameters())

        self.features.eval()

        try:
            dummy_input = torch.zeros(
                1,
                *input_shape,
                device=parameter.device,
                dtype=parameter.dtype,
            )

            output = self.features(dummy_input)

            return output.flatten(start_dim=1).shape[1]
        finally:
            self.features.train(was_training)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute classification logits for a batch of images.

        Args:
            x: Input tensor of shape (N, C, H, W), where N is the
                batch size and C, H and W match the configured input shape.

        Returns:
            Unnormalized class logits of shape (N, num_classes).
        """
        x = self.features(x)
        x = self.classifier(x)
        return x
