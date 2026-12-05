# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Temporal Convolutional Neural Network model."""

import pytest
import torch

from torchgeo.models import TempCNN


def test_output_shape() -> None:
    """Test TempCNN Output Shape."""
    model = TempCNN(input_size=3, hidden_size=16, num_layers=2, output_sequence_len=6)
    x = torch.randn(2, 12, 3)
    output = model(x)

    assert output.shape == (2, 6, 3)


def test_backward() -> None:
    """Test TempCNN backward Propogation."""
    model = TempCNN(input_size=3, hidden_size=16, num_layers=2, output_sequence_len=6)

    x = torch.randn(2, 12, 3)
    y = torch.randn(2, 6, 3)

    prediction = model(x)
    loss = torch.nn.functional.mse_loss(prediction, y)
    loss.backward()

    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()


def test_invalid_parameters() -> None:
    """Test TempCNN invalid parameters."""
    with pytest.raises(ValueError):
        TempCNN(input_size=0, hidden_size=16, output_sequence_len=6)

    with pytest.raises(ValueError):
        TempCNN(input_size=3, hidden_size=0, output_sequence_len=6)
    with pytest.raises(ValueError):
        TempCNN(input_size=3, hidden_size=16, num_layers=0, output_sequence_len=6)


def test_invalid_input() -> None:
    """Test TempCNN invalid input."""
    model = TempCNN(input_size=3, hidden_size=16, num_layers=2, output_sequence_len=6)
    # test its input dimensions
    with pytest.raises(ValueError):
        model(torch.randn(2, 3))

    # test its feature size
    with pytest.raises(ValueError):
        model(torch.randn(2, 12, 5))

    # Empty sequence
    with pytest.raises(ValueError):
        model(torch.randn(2, 0, 3))
