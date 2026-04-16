"""
SNPBERT: A BERT model specialized for SNP sequence analysis.

Implements the BERT architecture from the paper with:
- Token + positional embeddings
- TransformerEncoder (12 layers, 12 heads, d_model=120)
- MLM prediction head for pre-training
"""

import math
import torch
import torch.nn as nn
from config import (
    VOCAB_SIZE, BERT_HIDDEN_DIM, BERT_NUM_LAYERS, BERT_NUM_HEADS,
    BERT_FF_DIM, BERT_DROPOUT, BERT_MAX_POS, PAD_ID
)


class SNPBERTEmbeddings(nn.Module):
    """Token + positional embeddings for SNPBERT."""

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_dim=BERT_HIDDEN_DIM,
                 max_pos=BERT_MAX_POS, dropout=BERT_DROPOUT):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_pos, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        """
        Args:
            input_ids: (batch, seq_len) integer token IDs

        Returns:
            embeddings: (batch, seq_len, hidden_dim)
        """
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(position_ids)

        embeddings = self.layer_norm(token_emb + pos_emb)
        return self.dropout(embeddings)


class SNPBERT(nn.Module):
    """SNPBERT encoder model.

    Produces contextual token embeddings for each position in the input sequence.
    """

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_dim=BERT_HIDDEN_DIM,
                 num_layers=BERT_NUM_LAYERS, num_heads=BERT_NUM_HEADS,
                 ff_dim=BERT_FF_DIM, dropout=BERT_DROPOUT, max_pos=BERT_MAX_POS):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embeddings = SNPBERTEmbeddings(vocab_size, hidden_dim, max_pos, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, input_ids, attention_mask=None):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) with 1 for real tokens, 0 for padding

        Returns:
            sequence_output: (batch, seq_len, hidden_dim) contextual embeddings
        """
        embeddings = self.embeddings(input_ids)

        # Convert attention_mask to the format expected by TransformerEncoder
        # PyTorch expects True for positions to IGNORE (mask out)
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        sequence_output = self.encoder(
            embeddings,
            src_key_padding_mask=src_key_padding_mask
        )
        return sequence_output


class SNPBERTForMLM(nn.Module):
    """SNPBERT with Masked Language Modeling head for pre-training."""

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_dim=BERT_HIDDEN_DIM,
                 num_layers=BERT_NUM_LAYERS, num_heads=BERT_NUM_HEADS,
                 ff_dim=BERT_FF_DIM, dropout=BERT_DROPOUT, max_pos=BERT_MAX_POS):
        super().__init__()
        self.bert = SNPBERT(vocab_size, hidden_dim, num_layers, num_heads,
                            ff_dim, dropout, max_pos)

        # MLM prediction head
        self.mlm_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            labels: (batch, seq_len) with -100 for non-masked positions

        Returns:
            If labels provided: (loss, logits)
            Otherwise: logits of shape (batch, seq_len, vocab_size)
        """
        sequence_output = self.bert(input_ids, attention_mask)
        logits = self.mlm_head(sequence_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

        if loss is not None:
            return loss, logits
        return logits

    def get_encoder(self):
        """Return the underlying SNPBERT encoder (without MLM head)."""
        return self.bert


if __name__ == "__main__":
    # Quick test
    model = SNPBERTForMLM()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"SNPBERT parameters: {total_params:,}")

    # Test forward pass
    batch_size, seq_len = 4, 50
    dummy_ids = torch.randint(5, VOCAB_SIZE, (batch_size, seq_len))
    dummy_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    dummy_labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    dummy_labels[:, 5:10] = torch.randint(5, VOCAB_SIZE, (batch_size, 5))

    loss, logits = model(dummy_ids, dummy_mask, dummy_labels)
    print(f"Loss: {loss.item():.4f}")
    print(f"Logits shape: {logits.shape}")  # (4, 50, 10005)
