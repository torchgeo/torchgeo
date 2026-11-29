# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Sequence to Sequence (Seq2Seq) Model."""

import random
from typing import Literal, cast

import torch
from torch import Tensor, nn


class Encoder(nn.Module):
    """Encoder for Seq2Seq."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        network_type: Literal['rnn', 'gru', 'lstm', 'transformer'] = 'lstm',
        nhead: int = 4,
    ) -> None:
        """Initialize a new Encoder.

        Args:
            input_size: The number of features in the input.
            hidden_size: The number of features in the hidden state.
            num_layers: The number of layers.
            network_type: The network types support rnn, gru, lstm and transformer. Defaults to 'lstm'.
            nhead: Number of attention heads used by the Transformer.
        """
        super().__init__()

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
            case 'transformer':
                if hidden_size % nhead != 0:
                    raise ValueError('hidden_size must be divisible by nhead')

                self.input_projection = nn.Linear(input_size, hidden_size)

                self.position_embedding = nn.Embedding(512, hidden_size)

                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size, nhead=nhead, batch_first=True
                )

                self.transformer_encoder = nn.TransformerEncoder(
                    encoder_layer, num_layers=num_layers
                )
            case _:
                raise ValueError(f'Unsupported network_type: {network_type}')

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Forward pass of the encoder.

        Args:
            x: Input sequence of shape (b, sequence length, input_size).

        Returns:
            Hidden and cell states.
        """
        if self.network_type == 'transformer':
            x = self.input_projection(x)

            sequence_length = x.size(1)

            if sequence_length > self.position_embedding.num_embeddings:
                raise ValueError('Input sequence is too long')

            positions = torch.arange(sequence_length, device=x.device)

            x = x + self.position_embedding(positions).unsqueeze(0)

            memory = self.transformer_encoder(x)

            return memory, None

        # RNN / GRU/ LSTM
        output = self.rnn(x)

        if isinstance(self.rnn, nn.LSTM):
            _, (hidden, cell) = output
            return hidden, cell
        elif isinstance(self.rnn, nn.GRU | nn.RNN):
            _, hidden = output
            return hidden, None
        else:
            raise TypeError(f'Unsupported RNN type: {type(self.rnn)}')


class Decoder(nn.Module):
    """Decoder for Seq2Seq."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        network_type: Literal['rnn', 'gru', 'lstm', 'transformer'] = 'lstm',
        num_layers: int = 1,
        nhead: int = 4,
        output_sequence_len: int = 1,
        teacher_force_prob: float | None = None,
    ) -> None:
        """Initialize a new Decoder.

        Args:
            input_size: The number of features in the input.
            hidden_size: The number of features in the hidden state.
            network_type: The type of RNN cell to use, one of 'rnn', 'gru', 'lstm' and 'transformer'. Defaults to 'lstm'.
            num_layers: Number of layers. Defaults to 1.
            nhead: Number of attention heads used by the Transformer.
            output_sequence_len: The number of steps to predict forward. Defaults to 1.
            teacher_force_prob: Probability of using teacher forcing. If None, does not
                use teacher forcing. Defaults to None.
        """
        super().__init__()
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
            case 'transformer':
                if nhead <= 0 or hidden_size % nhead != 0:
                    raise ValueError('Invalid nhead')

                self.input_projection = nn.Linear(input_size, hidden_size)

                self.position_embedding = nn.Embedding(512, hidden_size)

                decoder_layer = nn.TransformerDecoderLayer(
                    d_model=hidden_size, nhead=nhead, batch_first=True
                )

                self.transformer_decoder = nn.TransformerDecoder(
                    decoder_layer, num_layers=num_layers
                )
            case _:
                raise ValueError(f'Unsupported network_type: {network_type}')

        self.fc = nn.Linear(hidden_size, input_size)
        self.output_size = input_size
        self.output_sequence_len = output_sequence_len
        self.teacher_force_prob = teacher_force_prob

    def forward(
        self,
        input: Tensor,
        hidden: Tensor | None = None,
        cell: Tensor | None = None,
        *,
        memory: Tensor | None = None,
    ) -> Tensor:
        """Perform a forward pass through the decoder.

        Args:
            input: Input sequence tensor of shape.
            hidden: Initial hidden state for recurrent decoders.
            cell: Initial cell state for the LSTM decoder.
            memory: Encoder output features used by the Transformer decoder for cross-attention.

        Returns:
            Predicted sequence tensor of shape.
        """
        if self.network_type == 'transformer':
            if memory is None:
                raise ValueError('No encoder memory')
            return self.forward_transformer(input, memory)

        if hidden is None:
            raise ValueError('No hidden state')

        if self.network_type == 'lstm' and cell is None:
            raise ValueError('No cell state for LSTM')

        return self.forward_recurrent(input, hidden, cell)

    def forward_recurrent(
        self, input: Tensor, hidden: Tensor, cell: Tensor | None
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
            elif isinstance(self.rnn, nn.GRU | nn.RNN):
                _, hidden = self.rnn(current_input, hidden)
            else:
                raise TypeError(f'Unsupported RNN type: {type(self.rnn)}')
            last_layer_hidden = hidden[-1]
            output = self.fc(last_layer_hidden).unsqueeze(1)

            predictions.append(output)

            if t < self.output_sequence_len - 1:
                teacher_force = (
                    self.training
                    and self.teacher_force_prob is not None
                    and input.size(1) > t + 1
                    and random.random() < self.teacher_force_prob
                )

                if teacher_force:
                    current_input = input[:, t + 1 : t + 2, :]
                else:
                    current_input = output

        return torch.cat(predictions, dim=1)

    def forward_transformer(self, input: Tensor, memory: Tensor) -> Tensor:
        """Perform Transformer-based sequence decoding with causal attention.

        Args:
            input: Decoder input tensor of shape (batch_size, sequence_length, input_size).
            memory: Encoder output tensor of shape (batch_size, encoder_sequence_length, hidden_size).

        Returns:
            Predicted sequence tensor of shape (batch_size, sequence_length, input_size).

        """
        sequence_length = input.size(1)
        if sequence_length > self.position_embedding.num_embeddings:
            raise ValueError('Decoder sequence is too long')

        if (
            memory.ndim != 3
            or memory.size(0) != input.size(0)
            or memory.size(2) != self.fc.in_features
        ):
            raise ValueError('Invalid encoder memory shape')

        x = self.input_projection(input)

        positions = torch.arange(sequence_length, device=input.device)

        x = x + self.position_embedding(positions).unsqueeze(0)

        causal_mask = torch.triu(
            torch.ones(
                sequence_length, sequence_length, device=input.device, dtype=torch.bool
            ),
            diagonal=1,
        )

        decoded = self.transformer_decoder(tgt=x, memory=memory, tgt_mask=causal_mask)

        return cast(Tensor, self.fc(decoded))


class Seq2Seq(nn.Module):
    """Sequence-to-Sequence (Seq2Seq)."""

    def __init__(
        self,
        input_size: int,
        network_type: Literal['rnn', 'gru', 'lstm', 'transformer'] = 'lstm',
        hidden_size: int = 1,
        output_sequence_len: int = 1,
        num_layers: int = 1,
        teacher_force_prob: float | None = None,
        nhead: int = 4,
    ) -> None:
        """Initialize a new Seq2Seq model.

        Args:
            input_size: The number of features in the input.
            network_type: The type of RNN cell to use, one of 'rnn', 'gru' or 'lstm'. Defaults to 'lstm'.
            hidden_size: The number of features in the hidden states of the encoder and decoder. Defaults to 1.
            output_sequence_len: The number of steps to predict forward. Defaults to 1.
            num_layers: Number of layers in the encoder and decoder. Defaults to 1.
            teacher_force_prob: Probability of using teacher forcing. If None, does not
                use teacher forcing. Defaults to None.
            nhead: Number of attention heads used by the Transformer.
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
            nhead=nhead,
        )
        self.decoder = Decoder(
            input_size=input_size,
            hidden_size=hidden_size,
            network_type=network_type,
            num_layers=num_layers,
            nhead=nhead,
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
        if future_targets is not None and self.training:
            expected_shape = (
                past_targets.size(0),
                self.output_sequence_len,
                self.input_size,
            )
            if future_targets.shape != expected_shape:
                raise ValueError('future target has an invalid shape')

        start = past_targets[:, -1:, :]

        # Transformer
        if self.network_type == 'transformer':
            memory, _ = self.encoder(past_targets)

            if self.training and future_targets is not None:
                decoder_input = torch.cat([start, future_targets[:, :-1, :]], dim=1)

                return cast(Tensor, self.decoder(decoder_input, memory=memory))
            decoder_input = start
            predictions = []

            for step in range(self.output_sequence_len):
                decoded = self.decoder(decoder_input, memory=memory)

                next_prediction = decoded[:, -1:, :]
                predictions.append(next_prediction)

                if step < self.output_sequence_len - 1:
                    decoder_input = torch.cat([decoder_input, next_prediction], dim=1)

            return cast(Tensor, self.decoder(decoder_input, memory=memory))

        # RNN / LSTM / GRU
        hidden, cell = self.encoder(past_targets)

        decoder_input = start

        if self.training and future_targets is not None:
            decoder_input = torch.cat([start, future_targets[:, :-1, :]], dim=1)

        return cast(Tensor, self.decoder(decoder_input, hidden, cell))
