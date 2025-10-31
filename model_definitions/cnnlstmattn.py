import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F
from typing import Tuple 


class CnnBiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        cnn_out_channels: int = 64,
        cnn_kernel_size: int = 3,
        pool_size: int = 2,
        lstm_hidden_size: int = 128,
        num_lstm_layers: int = 2,
        dropout_rate: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        self.cnn = nn.Conv1d(
            in_channels=embedding_dim,
            out_channels=cnn_out_channels,
            kernel_size=cnn_kernel_size,
            padding=1
        )
        self.relu = nn.ReLU()
        self.pool_size = pool_size
        self.pool = nn.MaxPool1d(kernel_size=self.pool_size, ceil_mode=True)
        
        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout_rate if num_lstm_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.attention_W = nn.Linear(
            lstm_hidden_size * 2, lstm_hidden_size
        )
        self.attention_v = nn.Linear(lstm_hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(lstm_hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        cnn_input = embedded.permute(0, 2, 1)
        cnn_out = self.relu(self.cnn(cnn_input))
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
        
        packed_output, (hidden, _) = self.lstm(packed)
        
        lstm_out, _ = pad_packed_sequence(packed_output, batch_first=True)
        u = torch.tanh(self.attention_W(lstm_out))

        scores = self.attention_v(u).squeeze(-1)
        
        S_new = lstm_out.shape[1]
        device = input_ids.device
        mask = torch.arange(S_new).to(device) >= new_lengths.unsqueeze(1).to(device)
        
        scores.masked_fill_(mask, -float('inf'))
        weights = F.softmax(scores, dim=1) 
        
        context = torch.bmm(weights.unsqueeze(1), lstm_out)
        context = context.squeeze(1) # (B, H*2)
        
        context = self.dropout(context)
        logits = self.classifier(context)
        
        return logits