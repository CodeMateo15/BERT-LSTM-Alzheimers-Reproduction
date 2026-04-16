"""
Central configuration for SNPBERT-LSTM re-implementation.
Based on: Kim et al., "Enhancing Genomic Data Representation Through BERT-LSTM Hybrid Architecture"
IEEE Access, 2025. DOI: 10.1109/ACCESS.2025.3560282
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ── Dataset ────────────────────────────────────────────────────────────────
NUM_PARTICIPANTS = 623
NUM_AD = 338
NUM_NC = 285
SEED = 42

# 10 AD-associated genes from AlzGene meta-analysis (name -> number of SNPs)
GENE_SNP_COUNTS = {
    "ABCA7":   133,
    "APOE":      6,
    "BIN1":    252,
    "CLU":      39,
    "CR1":     253,
    "PICALM":  322,
    "MS4A6A":   25,
    "CD33":     24,
    "MS4A4E":  129,
    "CD2AP":   333,
}
GENE_NAMES = list(GENE_SNP_COUNTS.keys())
NUM_GENES = len(GENE_NAMES)

# ── Tokenization ───────────────────────────────────────────────────────────
K = 4                           # k-mer size
NUM_DIPLOID_CHARS = 10          # number of distinct diploid encodings (A-J)
NUM_SPECIAL_TOKENS = 5          # PAD, UNK, CLS, SEP, MASK
VOCAB_SIZE = NUM_DIPLOID_CHARS ** K + NUM_SPECIAL_TOKENS  # 10005

# Special token IDs
PAD_ID  = 0
UNK_ID  = 1
CLS_ID  = 2
SEP_ID  = 3
MASK_ID = 4

MAX_SEQ_LEN = 336  # max gene SNP count (CD2AP=333) - K + 1 + 2 (CLS/SEP) = 332, round up

# ── SNPBERT ────────────────────────────────────────────────────────────────
BERT_HIDDEN_DIM    = 120
BERT_NUM_LAYERS    = 12
BERT_NUM_HEADS     = 12
BERT_FF_DIM        = 480        # 4 * hidden_dim (standard BERT ratio)
BERT_DROPOUT       = 0.1
BERT_MAX_POS       = 512

# MLM pre-training
MLM_MASK_PROB      = 0.15
MLM_MASK_REPLACE   = 0.80      # of masked tokens, replace with [MASK]
MLM_MASK_RANDOM    = 0.10      # replace with random token
MLM_MASK_KEEP      = 0.10      # keep original

# ── LSTM ───────────────────────────────────────────────────────────────────
LSTM_INPUT_DIM     = BERT_HIDDEN_DIM  # 120
LSTM_HIDDEN_DIM    = 120
LSTM_NUM_LAYERS    = 1
LSTM_DROPOUT       = 0.0       # no dropout with single layer

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE         = 32
MLM_EPOCHS         = 50
MLM_LR             = 1e-4
MLM_WEIGHT_DECAY   = 0.01

CLASSIFY_EPOCHS    = 30
CLASSIFY_LR        = 1e-4
CLASSIFY_WEIGHT_DECAY = 0.01

NUM_FOLDS          = 5
TRAIN_RATIO        = 0.70
VAL_RATIO          = 0.10
TEST_RATIO         = 0.20

# ── Fast mode (reduced for quick testing on CPU) ──────────────────────────
FAST_MODE = False

def apply_fast_mode():
    """Override globals for faster testing."""
    global BERT_NUM_LAYERS, MLM_EPOCHS, CLASSIFY_EPOCHS, BATCH_SIZE
    BERT_NUM_LAYERS = 4
    MLM_EPOCHS      = 10
    CLASSIFY_EPOCHS = 10
    BATCH_SIZE      = 16


def update_from_dataset(dataset):
    """Update config globals based on actual dataset (e.g., real ADNI data).

    Call this after loading the dataset so that NUM_PARTICIPANTS, GENE_SNP_COUNTS,
    and MAX_SEQ_LEN reflect the real data rather than synthetic defaults.
    """
    global NUM_PARTICIPANTS, NUM_AD, NUM_NC, GENE_SNP_COUNTS, MAX_SEQ_LEN
    NUM_PARTICIPANTS = len(dataset)
    NUM_AD = sum(1 for p in dataset if p["label"] == 1)
    NUM_NC = sum(1 for p in dataset if p["label"] == 0)
    GENE_SNP_COUNTS = {gene: len(dataset[0][gene]) for gene in GENE_NAMES}
    max_snps = max(GENE_SNP_COUNTS.values())
    # k-mers + CLS + SEP + small buffer
    MAX_SEQ_LEN = max_snps - K + 1 + 2 + 4
