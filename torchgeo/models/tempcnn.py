# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Pre-trained TempCNN models."""

import torch
from torch import nn


class TempCNN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_sequence_len: int,
        num_layers: int = 2,
        kernel_size: int = 3,
        pool_size: int = 8,
    ) -> None:
        super().__init__()

        self.input_size = input_size
        self.output_sequence_len = output_sequence_len

        layers = []
        in_channels = input_size

        """ parameters test before convolution """
        if input_size <= 0:
            raise ValueError('input_size must be positive')
        if hidden_size <= 0:
            raise ValueError('hidden_size must be positive')
        if num_layers <= 0:
            raise ValueError('num_layers must be positive')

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
        batch_size = x.size(0)

        """ parameters test before forward propagation """
        if x.ndim != 3:
            raise ValueError('Expected input shape (B, T, C)')
        if x.size(1) == 0:
            raise ValueError('Sequence must be nonempty')
        if x.size(2) != self.input_size:
            raise ValueError('Incorrect feature dimension')

        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.pool(x)
        x = x.flatten(start_dim=1)
        x = self.fc(x)

        return x.reshape(batch_size, self.output_sequence_len, self.input_size)
