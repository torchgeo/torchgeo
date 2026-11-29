import pytest
import torch
from torch import Tensor, nn

from torchgeo.models import Seq2Seq
from torchgeo.models.seq2seq import Decoder, Encoder

""" 
Parameterized Testing
    This is equal to:
        test_output_shape("rnn")
        test_output_shape("gru")
        test_output_shape("lstm")
        test_output_shape("transformer")
"""


@pytest.mark.parametrize('network_type', ['rnn', 'gru', 'lstm', 'transformer'])

# test the shape
def test_output_shape(network_type: str) -> None:
    model = Seq2Seq(
        input_size=3,
        network_type=network_type,
        hidden_size=16,
        num_layers=2,
        output_sequence_len=5,
        nhead=4,
    )

    past_targets = torch.randn(2, 12, 3)  # fake test data

    model.eval()
    with torch.no_grad():
        predictions = model(past_targets)

    assert predictions.shape == (2, 5, 3)


# test the backward
@pytest.mark.parametrize('network_type', ['rnn', 'gru', 'lstm', 'transformer'])
def test_backward(network_type: str) -> None:
    model = Seq2Seq(
        input_size=3,
        network_type=network_type,
        hidden_size=16,
        num_layers=2,
        output_sequence_len=5,
        nhead=4,
    )
    past_targets = torch.randn(2, 12, 3)
    future_targets = torch.randn(2, 5, 3)

    model.train()

    predictions = model(past_targets, future_targets)

    loss = torch.nn.functional.mse_loss(predictions, future_targets)

    loss.backward()

    gradients = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]

    assert len(gradients) > 0
    assert all(torch.isfinite(g).all() for g in gradients)


# test teacher forcing
@pytest.mark.parametrize('network_type', ['rnn', 'gru', 'lstm'])
def test_teacher_forcing(network_type: str) -> None:
    model = Seq2Seq(
        input_size=1,
        network_type=network_type,
        hidden_size=16,
        num_layers=1,
        output_sequence_len=3,
        teacher_force_prob=1.0,
        nhead=4,
    )

    model = Seq2Seq(
        input_size=1,
        network_type=network_type,
        hidden_size=16,
        num_layers=1,
        output_sequence_len=3,
        teacher_force_prob=1.0,
        nhead=4,
    )

    past_targets = torch.tensor([[[1.0], [2.0], [3.0]]])

    future_targets = torch.tensor([[[4.0], [5.0], [6.0]]])

    recorded_input = []

    def capture_input(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        current_input = args[0]
        recorded_input.append(current_input.detach().clone())

    handle = model.decoder.rnn.register_forward_pre_hook(capture_input)

    try:
        predictions = model(past_targets, future_targets)
    finally:
        handle.remove()

    expected_input = [3.0, 4.0, 5.0]

    assert len(recorded_input) == 3
    assert predictions.shape == (1, 3, 1)

    for step, expected_value in enumerate(expected_input):
        expected = torch.tensor([[[expected_value]]])

        torch.testing.assert_close(recorded_input[step], expected)


# inference
@pytest.mark.parametrize('network_type', ['rnn', 'gru', 'lstm', 'transformer'])
def test_inference(network_type: str) -> None:
    model = Seq2Seq(
        input_size=3,
        network_type=network_type,
        hidden_size=16,
        num_layers=2,
        output_sequence_len=5,
        teacher_force_prob=1.0,
        nhead=4,
    )

    past_targets = torch.randn(2, 12, 3)

    future_targets = torch.randn(2, 5, 3)

    different_future_targets = torch.randn(2, 5, 3) * 10

    model.eval()

    prediction_1 = model(past_targets)

    prediction_2 = model(past_targets, future_targets)

    prediction_3 = model(past_targets, different_future_targets)

    torch.testing.assert_close(prediction_1, prediction_2)

    torch.testing.assert_close(prediction_1, prediction_3)


def test_causal_mask() -> None:
    """Check that future decoder input cannot affect past outputs."""
    torch.manual_seed(42)

    model = Seq2Seq(
        input_size=1,
        network_type='transformer',
        hidden_size=16,
        num_layers=2,
        output_sequence_len=4,
        nhead=4,
    )

    model.eval()

    input_a = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])

    input_b = torch.tensor([[[1.0], [2.0], [99.0], [100.0]]])

    memory = torch.randn(1, 6, 16)

    with torch.no_grad():
        outputs_a = model.decoder(input_a, memory=memory)

        outputs_b = model.decoder(input_b, memory=memory)

    assert outputs_a.shape == (1, 4, 1)
    assert outputs_b.shape == (1, 4, 1)

    torch.testing.assert_close(
        outputs_a[:, :2, :], outputs_b[:, :2, :], rtol=1e-5, atol=1e-6
    )


def test_default_lstm_api() -> None:
    """Check the default Seq2Seq configuration."""

    model = Seq2Seq(input_size=1)

    assert model.network_type == 'lstm'

    past_targets = torch.randn(2, 3, 1)

    model.eval()

    with torch.no_grad():
        predictions = model(past_targets)

    assert predictions.shape == (2, 1, 1)
    assert torch.isfinite(predictions).all()


@pytest.mark.parametrize('network_type', ['rnn', 'gru', 'lstm'])
@pytest.mark.parametrize('teacher_force_prob', [0.0, None])
def test_no_teacher_forcing(
    network_type: str, teacher_force_prob: float | None
) -> None:
    """Check recurrent prediction without teacher forcing."""

    model = Seq2Seq(
        input_size=1,
        network_type=network_type,
        hidden_size=16,
        num_layers=1,
        output_sequence_len=3,
        teacher_force_prob=teacher_force_prob,
    )

    model.train()

    past = torch.tensor([[[1.0], [2.0], [3.0]]])

    future_a = torch.tensor([[[4.0], [5.0], [6.0]]])

    future_b = torch.tensor([[[40.0], [50.0], [60.0]]])

    output_a = model(past, future_a)
    output_b = model(past, future_b)

    torch.testing.assert_close(output_a, output_b)


# the part for transformer


def test_transformer_target_shift() -> None:
    """Check shifted targets in Transformer training."""

    model = Seq2Seq(
        input_size=1,
        network_type='transformer',
        hidden_size=16,
        num_layers=1,
        output_sequence_len=3,
        nhead=4,
    )

    model.train()

    past_targets = torch.tensor([[[1.0], [2.0], [3.0]]])

    future_targets = torch.tensor([[[4.0], [5.0], [6.0]]])

    recorded_input = []

    def capture_input(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        recorded_input.append(args[0].detach().clone())

    handle = model.decoder.register_forward_pre_hook(capture_input)

    try:
        predictions = model(past_targets, future_targets)
    finally:
        handle.remove()

    expected = torch.tensor([[[3.0], [4.0], [5.0]]])

    assert len(recorded_input) == 1

    torch.testing.assert_close(recorded_input[0], expected)

    assert predictions.shape == (1, 3, 1)


@pytest.mark.parametrize('module', [Encoder, Decoder])
def test_invalid_transformer_heads(module: type[Encoder] | type[Decoder]) -> None:
    with pytest.raises(ValueError):
        module(input_size=2, hidden_size=10, network_type='transformer', nhead=4)


def test_encoder_sequence_too_long() -> None:
    encoder = Encoder(input_size=2, hidden_size=8, network_type='transformer', nhead=4)

    x = torch.randn(1, 513, 2)

    with pytest.raises(ValueError, match='too long'):
        encoder(x)


def test_decoder_sequence_too_long() -> None:
    decoder = Decoder(input_size=2, hidden_size=8, network_type='transformer', nhead=4)

    x = torch.randn(1, 513, 2)
    memory = torch.randn(1, 4, 8)

    with pytest.raises(ValueError, match='too long'):
        decoder(x, memory=memory)


def test_decoder_missing_states() -> None:
    x = torch.randn(1, 1, 2)

    gru = Decoder(2, 8, network_type='gru')

    with pytest.raises(ValueError, match='No hidden state'):
        gru(x)

    lstm = Decoder(2, 8, network_type='lstm')
    hidden = torch.randn(1, 1, 8)

    with pytest.raises(ValueError, match='No cell state'):
        lstm(x, hidden=hidden)

    transformer = Decoder(2, 8, network_type='transformer', nhead=4)

    with pytest.raises(ValueError, match='No encoder memory'):
        transformer(x)


def test_invalid_encoder_memory() -> None:
    decoder = Decoder(input_size=2, hidden_size=8, network_type='transformer', nhead=4)

    x = torch.randn(1, 3, 2)
    invalid_memory = torch.randn(1, 4, 7)

    with pytest.raises(ValueError, match='memory shape'):
        decoder(x, memory=invalid_memory)


def test_invalid_future_targets_shape() -> None:
    model = Seq2Seq(
        input_size=2, hidden_size=8, network_type='gru', output_sequence_len=3
    )

    model.train()

    past = torch.randn(2, 5, 2)
    invalid_future = torch.randn(2, 4, 2)

    with pytest.raises(ValueError, match='invalid shape'):
        model(past, invalid_future)


@pytest.mark.parametrize('model_class', [Encoder, Decoder])
def test_invalid_network_type(model_class: type[Encoder] | type[Decoder]) -> None:
    with pytest.raises(ValueError, match='Unsupported network_type'):
        model_class(
            input_size=3,
            hidden_size=8,
            network_type='invalid',  # type: ignore[arg-type]
        )


def test_encoder_unsupported_rnn_type() -> None:
    encoder = Encoder(input_size=3, hidden_size=8, network_type='gru')

    encoder.rnn = torch.nn.Identity()

    x = torch.randn(2, 5, 3)

    with pytest.raises(TypeError, match='Unsupported RNN type'):
        encoder(x)


def test_decoder_unsupported_rnn_type() -> None:
    decoder = Decoder(input_size=3, hidden_size=8, network_type='gru')

    decoder.rnn = torch.nn.Identity()

    x = torch.randn(2, 1, 3)
    hidden = torch.randn(1, 2, 8)

    with pytest.raises(TypeError, match='Unsupported RNN type'):
        decoder(x, hidden=hidden)
