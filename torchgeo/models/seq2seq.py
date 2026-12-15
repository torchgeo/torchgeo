# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

# Adapted from https://github.com/keves1/torchgeo/blob/seq2seq-model/torchgeo/models/seq2seq.py

"""Sequence to Sequence (Seq2Seq) Model."""

from typing import Literal

import torch
from torch import Tensor, nn


class Encoder(nn.Module):
    """Encoder for Seq2Seq."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        network_type: Literal['rnn', 'gru', 'lstm'] = 'lstm',
    ) -> None:
        """Initialize a new Encoder.

        Args:
            input_size: The number of features in the input.
            hidden_size: The number of features in the hidden state.
            num_layers: The number of layers.
            Network_type: The network types support rnn, gru, lstm and Transformer. Defaults to 'lstm'.
        """
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.network_type = network_type

        # define the network
        match network_type:
            case 'rnn':
                self.rnn: nn.Module = nn.RNN(
                    input_size, hidden_size, num_layers, batch_first=True
                )
            case 'gru':
                self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
            case 'lstm':
                self.rnn = nn.LSTM(
                    input_size, hidden_size, num_layers, batch_first=True
                )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Forward pass of the encoder.

        Args:
            x: Input sequence of shape (b, sequence length, input_size).

        Returns:
            Hidden and cell states.
        """

        # RNN
        output = self.rnn(x)

        if isinstance(self.rnn, nn.LSTM):
            _, (hidden, cell) = output
            return hidden, cell
        else:
            _, hidden = output
            return hidden, None


class Decoder(nn.Module):
    """Decoder for Seq2Seq."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        network_type: Literal['rnn', 'gru', 'lstm'] = 'lstm',
        num_layers: int = 1,
        output_sequence_len: int = 1,
        teacher_force_prob: float | None = None,
    ) -> None:
        """Initialize a new Decoder.

        Args:
            input_size: The number of features in the input.
            hidden_size: The number of features in the hidden state.
            network_type: The type of RNN cell to use, one of 'rnn', 'gru' or 'lstm'. Defaults to 'lstm'.
            num_layers: Number of layers. Defaults to 1.
            output_sequence_len: The number of steps to predict forward. Defaults to 1.
            teacher_force_prob: Probability of using teacher forcing. If None, does not
                use teacher forcing. Defaults to None.
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.network_type = network_type
        match network_type:
            case 'rnn':
                self.rnn: nn.Module = nn.RNN(
                    input_size, hidden_size, num_layers, batch_first=True
                )
            case 'gru':
                self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
            case 'lstm':
                self.rnn = nn.LSTM(
                    input_size, hidden_size, num_layers, batch_first=True
                )

        self.fc = nn.Linear(hidden_size, input_size)
        self.output_size = input_size
        self.output_sequence_len = output_sequence_len
        self.teacher_force_prob = teacher_force_prob

    def forward(
        self, input: Tensor, hidden: Tensor | None = None, cell: Tensor | None = None
    ) -> Tensor:
        """Forward pass of the decoder.

        Args:
            input: Input sequence of shape (b, sequence length, input_size).
            hidden: hidden state from the encoder.
            cell: cell state from the encoder.

        Returns:
            Output sequence of shape (b, output_sequence_len, output_size).
        """
        current_input = input[:, 0:1, :]
        predictions = []

        for t in range(self.output_sequence_len):
            if isinstance(self.rnn, nn.LSTM):
                _, (hidden, cell) = self.rnn(current_input, (hidden, cell))
            else:
                _, hidden = self.rnn(current_input, hidden)

            last_layer_hidden = hidden[-1]
            output = self.fc(last_layer_hidden).unsqueeze(1)

            predictions.append(output)

            if t < self.output_sequence_len - 1:
                teacher_force = (
                    self.training
                    and self.teacher_force_prob is not None
                    and input.size(1) > t + 1
                    and torch.rand(()) < self.teacher_force_prob
                )

                if teacher_force:
                    current_input = input[:, t + 1 : t + 2, :]
                else:
                    current_input = output

        return torch.cat(predictions, dim=1)


class Seq2Seq(nn.Module):
    """Sequence-to-Sequence (Seq2Seq)."""

    def __init__(
        self,
        input_size: int,
        network_type: Literal['rnn', 'gru', 'lstm'] = 'lstm',
        hidden_size: int = 1,
        output_sequence_len: int = 1,
        num_layers: int = 1,
        teacher_force_prob: float | None = None,
    ) -> None:
        """Initialize a new Seq2Seq model.

        Args:
            input_size: The number of features in the input.
            rnn_type: The type of RNN cell to use, one of 'rnn', 'gru' or 'lstm'. Defaults to 'lstm'.
            encoder_indices: The indices of the encoder input. If None, uses all features. Defaults to None.
            decoder_indices: The indices of the decoder input. If None, uses all features. Defaults to None.
            hidden_size: The number of features in the hidden states of the encoder and decoder. Defaults to 1.
            output_sequence_len: The number of steps to predict forward. Defaults to 1.
            num_layers: Number of layers in the encoder and decoder. Defaults to 1.
            teacher_force_prob: Probability of using teacher forcing. If None, does not
                use teacher forcing. Defaults to None.
        """
        super().__init__()

        self.network_type = network_type
        self.input_size = input_size
        self.output_sequence_len = output_sequence_len

        self.encoder = Encoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            network_type=network_type,
        )
        self.decoder = Decoder(
            input_size=input_size,
            hidden_size=hidden_size,
            network_type=network_type,
            num_layers=num_layers,
            output_sequence_len=output_sequence_len,
            teacher_force_prob=teacher_force_prob,
        )

    def forward(
        self, past_targets: Tensor, future_targets: Tensor | None = None
    ) -> Tensor:
        """Forward pass of the model.

        Args:
            past_targets: Targets for past time steps.
            future_targets: Targets for future time steps.

        Returns:
            Output sequence of shape (b, output_sequence_len, output_size).
        """

        start = past_targets[:, -1:, :]

        # RNN / LSTM / GRU
        hidden, cell = self.encoder(past_targets)

        decoder_input = start

        if self.training and future_targets is not None:
            decoder_input = torch.cat([start, future_targets[:, :-1, :]], dim=1)

        return self.decoder(decoder_input, hidden, cell)