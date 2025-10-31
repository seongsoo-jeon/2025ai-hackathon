from __future__ import annotations
from typing import List, Tuple

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
import torch.nn.functional as F


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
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


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        num_filters: int = 64,
        filter_sizes: List[int] = [3, 4, 5],
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim, 
                out_channels=num_filters, 
                kernel_size=k,
            ) for k in filter_sizes
        ])
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        self.classifier = nn.Linear(
            num_filters * len(filter_sizes), num_classes
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        embedded = embedded.permute(0, 2, 1)
        
        conved = [self.relu(conv(embedded)) for conv in self.convs]
        
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved]
        
        combined = torch.cat(pooled, dim=1)
        combined = self.dropout(combined)
        
        logits = self.classifier(combined)
        
        return logits

# --- (새로 추가된 클래스) ---

class AttentionPool(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.attention_W = nn.Linear(feature_dim, feature_dim // 2)
        self.attention_v = nn.Linear(feature_dim // 2, 1, bias=False)

    def forward(self, cnn_out: torch.Tensor, mapped_lengths: torch.Tensor) -> torch.Tensor:
        inp = cnn_out.permute(0, 2, 1)
        
        u = torch.tanh(self.attention_W(inp))
        scores = self.attention_v(u).squeeze(-1)
        
        max_seq_len = inp.shape[1]
        device = inp.device
        mask = torch.arange(max_seq_len).to(device) >= mapped_lengths.unsqueeze(1).to(device)
        scores.masked_fill_(mask, -float('inf'))
        
        weights = F.softmax(scores, dim=1)
        
        context = torch.bmm(weights.unsqueeze(1), inp)
        return context.squeeze(1)


class TextCnnAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        num_filters: int = 64,
        filter_sizes: List[int] = [3, 4, 5],
        dropout: float = 0.5,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim, 
                out_channels=num_filters, 
                kernel_size=k,
            ) for k in filter_sizes
        ])
        
        self.attn_pools = nn.ModuleList([
            AttentionPool(num_filters) for _ in filter_sizes
        ])
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        self.classifier = nn.Linear(
            num_filters * len(filter_sizes), num_classes
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        embedded = embedded.permute(0, 2, 1)
        
        conved = [self.relu(conv(embedded)) for conv in self.convs]
        
        pooled = []
        for i, conv_out in enumerate(conved):
            k = self.convs[i].kernel_size[0]
            
            mapped_lengths = (lengths - k + 1).clamp(min=1)
            
            pool = self.attn_pools[i](conv_out, mapped_lengths)
            pooled.append(pool)
            
        combined = torch.cat(pooled, dim=1)
        combined = self.dropout(combined)
        
        logits = self.classifier(combined)
        
        return logits

