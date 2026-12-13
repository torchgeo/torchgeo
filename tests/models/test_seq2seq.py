# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

from typing import Literal

import pytest
import torch

from torchgeo.models import Seq2Seq

NETWORKS = {'rnn': torch.nn.RNN, 'gru': torch.nn.GRU, 'lstm': torch.nn.LSTM}
CASES = [(1, 1, 1, 1, 1), (2, 3, 2, 4, 3), (7, 1, 3, 8, 6)]


@pytest.mark.parametrize('network_type', NETWORKS)
@pytest.mark.parametrize('batch,features,layers,hidden,steps', CASES)
@pytest.mark.parametrize('teacher_force_prob', [None, 0.0, 1.0])
@torch.no_grad()
def test_forward(
    network_type: Literal['rnn', 'gru', 'lstm'],
    batch: int,
    features: int,
    layers: int,
    hidden: int,
    steps: int,
    teacher_force_prob: float | None,
) -> None:
    """Test prediction type and its individual value."""
    model = Seq2Seq(
        input_size=features,
        network_type=network_type,
        hidden_size=hidden,
        num_layers=layers,
        output_sequence_len=steps,
        teacher_force_prob=teacher_force_prob,
    )
    x = torch.randn(batch, 5, features)
    y = torch.randn(batch, steps, features)
    prediction = model(x, y)
    assert prediction.shape == y.shape
    assert torch.isfinite(prediction).all()
    assert isinstance(model.encoder.rnn, NETWORKS[network_type])
    assert isinstance(model.decoder.rnn, NETWORKS[network_type])


@pytest.mark.parametrize('network_type', NETWORKS)
@torch.no_grad()
def test_teacher_forcing(network_type: Literal['rnn', 'gru', 'lstm']) -> None:
    """Test whether the teacher force could use the correct previous target."""
    torch.manual_seed(7)
    model = Seq2Seq(
        input_size=1,
        network_type=network_type,
        hidden_size=6,
        output_sequence_len=3,
        teacher_force_prob=1.0,
    )
    x = torch.randn(2, 5, 1)
    a = torch.zeros(2, 3, 1)
    b = a.clone()
    b[:, 0, :] = 10.0
    prediction_a = model(x, a)
    prediction_b = model(x, b)
    assert torch.allclose(prediction_a[:, 0], prediction_b[:, 0])
    assert not torch.allclose(prediction_a[:, 1], prediction_b[:, 1])


@pytest.mark.parametrize('network_type', NETWORKS)
@torch.no_grad()
def test_interference(network_type: Literal['rnn', 'gru', 'lstm']) -> None:
    """Test that inference is independent of future targets."""
    model = Seq2Seq(
        input_size=2,
        network_type=network_type,
        output_sequence_len=3,
        teacher_force_prob=1.0,
    )
    past = torch.randn(2, 5, 2)
    model.train()
    without_future = model(past)
    model.eval()
    inference = model(past)
    ignored_future = model(past, torch.randn(2, 3, 2))
    assert inference.shape == (2, 3, 2)
    assert torch.allclose(without_future, inference)
    assert torch.allclose(inference, ignored_future)


@pytest.mark.parametrize('network_type', NETWORKS)
def test_backward(network_type: Literal['rnn', 'gru', 'lstm']) -> None:
    """Test gradient propagation through the encoder and decoder."""
    model = Seq2Seq(
        input_size=2,
        network_type=network_type,
        hidden_size=5,
        output_sequence_len=4,
        teacher_force_prob=1.0,
    )
    past = torch.randn(2, 5, 2)
    future = torch.randn(2, 4, 2)
    loss = (model(past, future) - future).square().mean()
    loss.backward()
    for layer in (model.encoder.rnn, model.decoder.rnn, model.decoder.fc):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in layer.parameters()
        )
