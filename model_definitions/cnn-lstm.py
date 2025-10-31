"""CNN + Bidirectional LSTM text classifier."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CnnBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        cnn_out_channels: int = 64,
        cnn_kernel_size: int = 3,
        pool_size: int = 2,
        lstm_hidden_size: int = 128,
        num_lstm_layers: int = 1,
        dropout_rate: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        # === 1. CNN 레이어 ===
        # (Batch, In_Channels, SeqLen) 입력을 기대
        # In_Channels는 embedding_dim (128)
        self.cnn = nn.Conv1d(
            in_channels=embedding_dim,
            out_channels=cnn_out_channels,  # 64
            kernel_size=cnn_kernel_size,    # 3
            padding=1
        )
        self.relu = nn.ReLU()
        
        # === 2. Max Pooling 레이어 ===
        self.pool_size = pool_size
        self.pool = nn.MaxPool1d(
            kernel_size=self.pool_size,
            ceil_mode=True 
        )
        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout_rate if num_lstm_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(lstm_hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        
        cnn_input = embedded.permute(0, 2, 1)
        cnn_out = self.cnn(cnn_input)
        cnn_out = self.relu(cnn_out)
        
        pooled = self.pool(cnn_out)
        
        lstm_input = pooled.permute(0, 2, 1)
        new_lengths = torch.ceil(lengths.float() / self.pool_size).long()
        new_lengths = torch.clamp(new_lengths, min=1)

        packed = pack_padded_sequence(
            lstm_input,
            new_lengths.cpu(), 
            batch_first=True,
            enforce_sorted=False,
        )
        
        
        _, (hidden, _) = self.lstm(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1] 
        combined = torch.cat([forward_hidden, backward_hidden], dim=1)
        
        combined = self.dropout(combined)
        logits = self.classifier(combined)
        
        return logits