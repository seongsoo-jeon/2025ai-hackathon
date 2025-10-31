import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        
        self.attention_W = nn.Linear(hidden_size * 2, hidden_size)
        self.attention_v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:

        gru_out, _ = self.gru(inputs)
        
        u = torch.tanh(self.attention_W(gru_out))
        
        scores = self.attention_v(u).squeeze(-1)
        
        max_seq_len = gru_out.shape[1]
        device = inputs.device
        
        mask = torch.arange(max_seq_len).to(device) >= lengths.unsqueeze(1).to(device)
        scores.masked_fill_(mask, -float('inf'))
        
        weights = F.softmax(scores, dim=1)

        context = torch.bmm(weights.unsqueeze(1), gru_out)
        context = context.squeeze(1) 
        
        return self.dropout(context)

class HierarchicalAttentionNetwork(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        word_hidden_size: int = 64, 
        sent_hidden_size: int = 64, 
        dropout_rate: float = 0.2,
        padding_idx: int = 0,
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        self.embedding_dropout = nn.Dropout(dropout_rate)
        
        self.word_encoder = AttentionEncoder(
            input_size=embedding_dim,
            hidden_size=word_hidden_size,
            dropout=dropout_rate
        )
        self.sent_encoder = AttentionEncoder(
            input_size=word_hidden_size * 2,
            hidden_size=sent_hidden_size,
            dropout=dropout_rate
        )
        self.classifier = nn.Linear(sent_hidden_size * 2, num_classes)

    def forward(
        self, 
        input_ids: torch.Tensor, 
        sent_lengths: torch.Tensor, 
        doc_lengths: torch.Tensor
    ) -> torch.Tensor:
        batch_size, num_sents, num_words = input_ids.shape
        device = input_ids.device
        
        embedded = self.embedding(input_ids)
        embedded = self.embedding_dropout(embedded)

        embedded_flat = embedded.view(batch_size * num_sents, num_words, -1)
        
        sent_lengths_flat = sent_lengths.view(-1).clamp(min=1)
        
        sent_vectors = self.word_encoder(embedded_flat, sent_lengths_flat)
        
        sent_vectors = sent_vectors.view(batch_size, num_sents, -1)
        
        doc_lengths = doc_lengths.clamp(min=1).to(device) # 길이는 최소 1
        doc_vector = self.sent_encoder(sent_vectors, doc_lengths)
        
        logits = self.classifier(doc_vector)
        
        return logits