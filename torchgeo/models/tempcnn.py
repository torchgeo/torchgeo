# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Pre-trained TempCNN models."""

import torch
from torch import nn


class TempCNN(nn.Module):
    """Temporal convolutional neural network (TempCNN).
    .. versionadded:: 0.11
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_sequence_len: int,
        num_layers: int = 2,
        kernel_size: int = 3,
        pool_size: int = 8,
    ) -> None:
        """Initialize a new TempCNN model.

        Args:
            input_size: The number of features in the input.
            hidden_size: The number of features in the hidden state.
            output_sequence_len: The steps of predictions.
            num_layers: The number of convolutional layers. Default to 2.
            kernel_size: The size of the convolutional kernel. Default to 3 (3x3).
            pool_size: Output length of the adaptive average pooling. Defaults to 8.
        """
        super().__init__()

        self.input_size = input_size
        self.output_sequence_len = output_sequence_len

        layers = []
        in_channels = input_size

        for _ in range(num_layers):
            layers.append(
                nn.Conv1d(
                    in_channels,
                    hidden_size,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                )
            )
            layers.append(nn.ReLU())
            in_channels = hidden_size

        self.conv = nn.Sequential(*layers)

        self.pool = nn.AdaptiveAvgPool1d(pool_size)

        self.fc = nn.Linear(hidden_size * pool_size, output_sequence_len * input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        Args: 
            x: Input tensor of shape (batch_size, sequence_length, input_size).

        Returns:
            Predicted tensor of shape
            (batch_size, output_sequence_len, input_size).
        """
        batch_size = x.size(0)

        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.pool(x)
        x = x.flatten(start_dim=1)
        x = self.fc(x)

        return x.reshape(batch_size, self.output_sequence_len, self.input_size)