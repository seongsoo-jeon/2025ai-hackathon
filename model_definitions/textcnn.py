import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class TextCNN(nn.Module):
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


