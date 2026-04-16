"""
LSTM embedding model for sequential integration of SNPBERT token embeddings.

Takes contextual token embeddings from SNPBERT (excluding CLS/SEP) and produces
a fixed-size gene embedding via LSTM's final hidden state.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from config import LSTM_INPUT_DIM, LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS, LSTM_DROPOUT


class LSTMEmbedder(nn.Module):
    """LSTM that compresses variable-length token embeddings into a fixed-size gene embedding.

    Equations from the paper (Hochreiter & Schmidhuber, 1997):
        f_t = sigma(W_f * [h_{t-1}, x_t] + b_f)       # forget gate
        i_t = sigma(W_i * [h_{t-1}, x_t] + b_i)       # input gate
        o_t = sigma(W_o * [h_{t-1}, x_t] + b_o)       # output gate
        C_t = f_t * C_{t-1} + i_t * tanh(W_c * [h_{t-1}, x_t] + b_c)
        h_t = o_t * tanh(C_t)

    The final hidden state h_T is used as the gene embedding.
    """

    def __init__(self, input_dim=LSTM_INPUT_DIM, hidden_dim=LSTM_HIDDEN_DIM,
                 num_layers=LSTM_NUM_LAYERS, dropout=LSTM_DROPOUT):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, token_embeddings, lengths):
        """
        Args:
            token_embeddings: (batch, seq_len, input_dim) - SNPBERT outputs
                              with CLS and SEP already removed.
            lengths: (batch,) - actual number of tokens per sequence
                     (after removing CLS/SEP).

        Returns:
            gene_embedding: (batch, hidden_dim) - fixed-size representation.
        """
        # Pack sequences for efficient LSTM processing
        # Clamp lengths to at least 1 to avoid errors
        lengths = lengths.clamp(min=1).cpu()

        packed = pack_padded_sequence(
            token_embeddings, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)

        # h_n shape: (num_layers, batch, hidden_dim)
        # Take the last layer's hidden state
        gene_embedding = h_n[-1]  # (batch, hidden_dim)
        return gene_embedding


if __name__ == "__main__":
    # Quick test
    model = LSTMEmbedder()
    print(f"LSTM parameters: {sum(p.numel() for p in model.parameters()):,}")

    batch_size = 4
    seq_len = 50
    dummy_emb = torch.randn(batch_size, seq_len, LSTM_INPUT_DIM)
    dummy_lengths = torch.tensor([50, 30, 20, 10])

    out = model(dummy_emb, dummy_lengths)
    print(f"Gene embedding shape: {out.shape}")  # (4, 120)
