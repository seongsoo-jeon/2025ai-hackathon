import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from torch.nn.utils.rnn import pack_padded_sequence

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
        
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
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
        
        conved = []
        for i, conv in enumerate(self.convs):
            conv_out = conv(embedded)
            bn_out = self.batch_norms[i](conv_out)
            relu_out = self.relu(bn_out)
            conved.append(relu_out)
        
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
