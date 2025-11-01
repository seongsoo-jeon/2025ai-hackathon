"""BiLSTM text classifier with Attention (trained from scratch)."""
#from __future_ import annotations

from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F  # F 임포트
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence # pad_packed_sequence 임포트

class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        
        self.attention_layer = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        
        packed_output, (hidden, _) = self.lstm(packed)
 
        output, output_lengths = pad_packed_sequence(packed_output, batch_first=True)

        attn_scores = self.attention_layer(output)

        mask = torch.arange(output.size(1), device=output.device)[None, :] >= output_lengths.to(output.device)[:, None]
        attn_scores = attn_scores.squeeze(-1)
        attn_scores = attn_scores.masked_fill(mask, -float('inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        

        context_vector = torch.bmm(attn_weights.unsqueeze(1), output)
        context_vector = context_vector.squeeze(1)
        context_vector = self.dropout(context_vector)
        logits = self.classifier(context_vector)
        return logits