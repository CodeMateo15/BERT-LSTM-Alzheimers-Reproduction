"""
Classification models built on SNPBERT + LSTM.

GeneClassifier: 10-class gene classification (which gene does this sequence belong to?)
ADClassifier: Binary AD/NC classification using all 10 gene embeddings per participant.
"""

import torch
import torch.nn as nn
from snpbert import SNPBERT
from lstm_model import LSTMEmbedder
from config import (
    VOCAB_SIZE, BERT_HIDDEN_DIM, BERT_NUM_LAYERS, BERT_NUM_HEADS,
    BERT_FF_DIM, BERT_DROPOUT, BERT_MAX_POS,
    LSTM_INPUT_DIM, LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS,
    NUM_GENES, CLS_ID, SEP_ID
)


class GeneClassifier(nn.Module):
    """SNPBERT -> LSTM -> FC for 10-class gene classification.

    This model classifies individual gene sequences into one of 10 gene classes.
    The LSTM final hidden state serves as the gene embedding, which is passed
    through a fully connected layer for classification.
    """

    def __init__(self, snpbert=None, num_classes=NUM_GENES,
                 hidden_dim=BERT_HIDDEN_DIM, freeze_bert=False):
        super().__init__()

        # Use provided SNPBERT or create a new one
        if snpbert is not None:
            self.bert = snpbert
        else:
            self.bert = SNPBERT()

        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.lstm = LSTMEmbedder(
            input_dim=hidden_dim,
            hidden_dim=LSTM_HIDDEN_DIM,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(LSTM_HIDDEN_DIM, num_classes),
        )

    def forward(self, input_ids, attention_mask, lengths):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            lengths: (batch,) real token count including CLS/SEP

        Returns:
            logits: (batch, num_classes)
            gene_embedding: (batch, hidden_dim) for visualization
        """
        # Get SNPBERT contextual embeddings
        sequence_output = self.bert(input_ids, attention_mask)

        # Remove CLS (index 0) and SEP (last real token) embeddings
        # Keep only the k-mer token embeddings
        # CLS is always at index 0; SEP is at index (length-1) for each sample
        # For simplicity, slice off first and last real token positions
        token_emb = sequence_output[:, 1:, :]  # remove CLS

        # Adjust lengths: subtract 2 for CLS and SEP
        kmer_lengths = (lengths - 2).clamp(min=1)

        # Zero out the SEP position in token_emb
        # (The LSTM uses pack_padded_sequence so padding beyond length is ignored)

        gene_embedding = self.lstm(token_emb, kmer_lengths)
        logits = self.classifier(gene_embedding)
        return logits, gene_embedding


class ADClassifier(nn.Module):
    """Binary AD/NC classifier using all 10 gene embeddings per participant.

    Processes each of the 10 genes through SNPBERT + LSTM to get gene embeddings,
    then concatenates them into a single 1200-dim vector for AD/NC classification.
    """

    def __init__(self, gene_classifier=None, snpbert=None, freeze_bert=False):
        super().__init__()

        if gene_classifier is not None:
            # Reuse the BERT + LSTM from a trained gene classifier
            self.bert = gene_classifier.bert
            self.lstm = gene_classifier.lstm
        else:
            self.bert = snpbert if snpbert is not None else SNPBERT()
            self.lstm = LSTMEmbedder()

        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Concatenation of 10 gene embeddings -> 10 * 120 = 1200
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(LSTM_HIDDEN_DIM * NUM_GENES, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
        )

    def forward(self, gene_input_ids, gene_attention_masks, gene_lengths):
        """
        Args:
            gene_input_ids: (batch, num_genes, seq_len)
            gene_attention_masks: (batch, num_genes, seq_len)
            gene_lengths: (batch, num_genes)

        Returns:
            logits: (batch, 2) for AD/NC classification
        """
        batch_size = gene_input_ids.size(0)
        all_embeddings = []

        for g in range(NUM_GENES):
            ids = gene_input_ids[:, g, :]        # (batch, seq_len)
            mask = gene_attention_masks[:, g, :]  # (batch, seq_len)
            lens = gene_lengths[:, g]             # (batch,)

            seq_out = self.bert(ids, mask)
            token_emb = seq_out[:, 1:, :]  # remove CLS
            kmer_lens = (lens - 2).clamp(min=1)
            gene_emb = self.lstm(token_emb, kmer_lens)
            all_embeddings.append(gene_emb)

        # Concatenate all gene embeddings: (batch, num_genes * hidden_dim)
        combined = torch.cat(all_embeddings, dim=1)
        logits = self.classifier(combined)
        return logits


if __name__ == "__main__":
    # Quick test - Gene Classifier
    gc = GeneClassifier()
    print(f"GeneClassifier params: {sum(p.numel() for p in gc.parameters()):,}")

    batch, seq = 4, 50
    ids = torch.randint(5, VOCAB_SIZE, (batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    lens = torch.full((batch,), seq, dtype=torch.long)
    logits, emb = gc(ids, mask, lens)
    print(f"Gene logits: {logits.shape}, embedding: {emb.shape}")

    # Quick test - AD Classifier
    adc = ADClassifier(gene_classifier=gc)
    gene_ids = torch.randint(5, VOCAB_SIZE, (batch, NUM_GENES, seq))
    gene_masks = torch.ones(batch, NUM_GENES, seq, dtype=torch.long)
    gene_lens = torch.full((batch, NUM_GENES), seq, dtype=torch.long)
    ad_logits = adc(gene_ids, gene_masks, gene_lens)
    print(f"AD logits: {ad_logits.shape}")
