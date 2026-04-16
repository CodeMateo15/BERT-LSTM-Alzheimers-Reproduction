"""
K-mer tokenizer for diploid-encoded SNP sequences.

Converts diploid character sequences (A-J) into k-mer token IDs suitable
for SNPBERT input. Implements overlapping k-mer extraction with special
tokens (CLS, SEP, PAD).
"""

import torch
import numpy as np
from config import (
    K, NUM_DIPLOID_CHARS, VOCAB_SIZE,
    PAD_ID, UNK_ID, CLS_ID, SEP_ID, MASK_ID, MAX_SEQ_LEN
)

# Character to integer mapping (A=0, B=1, ..., J=9)
CHAR_TO_INT = {chr(ord("A") + i): i for i in range(NUM_DIPLOID_CHARS)}


def kmer_to_id(kmer):
    """Convert a k-mer string to a unique token ID.

    Each character maps to digit 0-9, and the k-mer is treated as a
    base-10 number. Special tokens occupy IDs 0-4, so we offset by 5.

    Example: k=4, "ABCD" -> 0*1000 + 1*100 + 2*10 + 3 + 5 = 128
    """
    value = 0
    for ch in kmer:
        if ch not in CHAR_TO_INT:
            return UNK_ID
        value = value * NUM_DIPLOID_CHARS + CHAR_TO_INT[ch]
    return value + NUM_DIPLOID_CHARS  # offset past special tokens (0-4 reserved)
    # Note: offset is NUM_SPECIAL_TOKENS=5, but we use NUM_DIPLOID_CHARS
    # which is 10 -- let's fix this to use the correct offset


def kmer_to_id(kmer):
    """Convert a k-mer string to a unique token ID.

    IDs 0-4 are reserved for special tokens. K-mer IDs start at 5.
    """
    value = 0
    for ch in kmer:
        if ch not in CHAR_TO_INT:
            return UNK_ID
        value = value * NUM_DIPLOID_CHARS + CHAR_TO_INT[ch]
    return value + 5  # offset past PAD(0), UNK(1), CLS(2), SEP(3), MASK(4)


def tokenize_sequence(diploid_str, k=K, max_len=MAX_SEQ_LEN):
    """Tokenize a diploid-encoded sequence into k-mer token IDs.

    Args:
        diploid_str: String of characters A-J representing diploid genotypes.
        k: K-mer size (default 4).
        max_len: Maximum sequence length including CLS and SEP tokens.

    Returns:
        token_ids: List of integer token IDs [CLS, kmer1, kmer2, ..., SEP, PAD, ...]
        attention_mask: List of 1s (real tokens) and 0s (padding).
        length: Number of real tokens (including CLS and SEP).
    """
    # Extract overlapping k-mers
    kmers = []
    for i in range(len(diploid_str) - k + 1):
        kmer = diploid_str[i:i + k]
        kmers.append(kmer_to_id(kmer))

    # Add CLS at start, SEP at end
    token_ids = [CLS_ID] + kmers + [SEP_ID]
    length = len(token_ids)

    # Pad to max_len
    attention_mask = [1] * length + [0] * (max_len - length)
    token_ids = token_ids + [PAD_ID] * (max_len - length)

    # Truncate if too long
    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len - 1] + [SEP_ID]
        attention_mask = [1] * max_len
        length = max_len

    return token_ids, attention_mask, length


def tokenize_batch(sequences, k=K, max_len=MAX_SEQ_LEN):
    """Tokenize a batch of sequences.

    Args:
        sequences: List of diploid-encoded strings.

    Returns:
        input_ids: Tensor of shape (batch, max_len).
        attention_mask: Tensor of shape (batch, max_len).
        lengths: Tensor of shape (batch,).
    """
    all_ids = []
    all_masks = []
    all_lengths = []
    for seq in sequences:
        ids, mask, length = tokenize_sequence(seq, k, max_len)
        all_ids.append(ids)
        all_masks.append(mask)
        all_lengths.append(length)

    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(all_masks, dtype=torch.long),
        torch.tensor(all_lengths, dtype=torch.long),
    )


def apply_mlm_masking(input_ids, attention_mask, mask_prob=0.15,
                       mask_replace=0.80, mask_random=0.10, mask_keep=0.10):
    """Apply dynamic masking for MLM pre-training.

    Args:
        input_ids: Tensor (batch, seq_len).
        attention_mask: Tensor (batch, seq_len).
        mask_prob: Fraction of tokens to mask.

    Returns:
        masked_ids: Input with masking applied.
        labels: Original token IDs at masked positions, -100 elsewhere.
    """
    device = input_ids.device
    labels = input_ids.clone()
    masked_ids = input_ids.clone()

    # Probability matrix: only mask real tokens that aren't special
    prob_matrix = torch.full(input_ids.shape, mask_prob, device=device)
    # Don't mask special tokens (CLS, SEP, PAD)
    special_mask = (input_ids == PAD_ID) | (input_ids == CLS_ID) | (input_ids == SEP_ID)
    prob_matrix.masked_fill_(special_mask, 0.0)
    # Don't mask padding
    prob_matrix.masked_fill_(attention_mask == 0, 0.0)

    masked_indices = torch.bernoulli(prob_matrix).bool()

    # Set labels to -100 for non-masked tokens (ignored by cross-entropy)
    labels[~masked_indices] = -100

    # 80% of masked tokens -> [MASK]
    replace_mask = torch.bernoulli(
        torch.full(input_ids.shape, mask_replace, device=device)
    ).bool() & masked_indices
    masked_ids[replace_mask] = MASK_ID

    # 10% of masked tokens -> random token
    random_mask = torch.bernoulli(
        torch.full(input_ids.shape, mask_random / (1 - mask_replace), device=device)
    ).bool() & masked_indices & ~replace_mask
    random_tokens = torch.randint(5, VOCAB_SIZE, input_ids.shape, device=device)
    masked_ids[random_mask] = random_tokens[random_mask]

    # Remaining 10% keep original (already done since masked_ids starts as copy)

    return masked_ids, labels


if __name__ == "__main__":
    # Quick test
    test_seq = "ABCDEFGHIJ" * 5  # 50 characters
    ids, mask, length = tokenize_sequence(test_seq)
    print(f"Input length: {len(test_seq)}")
    print(f"Token IDs (first 20): {ids[:20]}")
    print(f"Attention mask (first 20): {mask[:20]}")
    print(f"Real token count: {length}")
    print(f"Expected k-mers: {len(test_seq) - K + 1} + 2 (CLS/SEP) = {len(test_seq) - K + 1 + 2}")
