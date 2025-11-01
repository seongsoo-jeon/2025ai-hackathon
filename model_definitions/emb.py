import torch
import torch.nn as nn

class EmbeddingBagModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        dropout: float = 0.5,
        padding_idx: int = 0,
        **kwargs
    ) -> None:
        super().__init__()
        
        self.embedding_bag = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
            mode='mean'
        )
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded_mean = self.embedding_bag(input_ids)
        dropped = self.dropout(embedded_mean)
        logits = self.classifier(dropped)
        return logits
