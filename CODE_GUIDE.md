# Code Guide: SNPBERT-LSTM Re-implementation

## How to Run

### Full Pipeline Commands

```bash
# ── With synthetic data (placeholder) ──
python main.py --step all              # Full pipeline end-to-end
python main.py --step all --fast       # Full pipeline, reduced model (4 layers, 10 epochs)

# ── With real ADNI data ──
python main.py --step all --real       # Full pipeline with real ADNI data
python main.py --step all --real --fast # Real data, reduced model (quick test)

# ── Individual steps ──
python main.py --step generate         # Step 1: Generate synthetic data only
python main.py --step pretrain --real  # Step 2: MLM pre-training only
python main.py --step classify --real  # Steps 3+4: Both classification tasks
python main.py --step gene --real      # Step 3: Gene classification only
python main.py --step ad --real        # Step 4: AD/NC classification only
python main.py --step evaluate --real  # Step 5: Evaluation & plots only

# ── Force CPU ──
python main.py --step all --real --device cpu

# ── Prepare real data from PLINK files (run once before --real) ──
python prepare_real_data.py                              # Default: Omni 2.5M, +-50kb padding
python prepare_real_data.py --european                   # Filter to European-ancestry only
python prepare_real_data.py --include-mci                # Include MCI subjects (grouped with AD)
python prepare_real_data.py --european --include-mci     # Both filters (recommended, closest to paper)
python prepare_real_data.py --plink adni1                # Use ADNI1 620K array instead
python prepare_real_data.py --padding 100000             # Increase gene region padding to +-100kb

# ── Individual files can also be run standalone ──
python data_generator.py     # Generate + save synthetic data, print summary
python tokenizer.py          # Quick tokenization test
python snpbert.py            # Quick forward pass test, print param count
python lstm_model.py         # Quick LSTM test, print param count
python classifier.py         # Quick test of both classifiers
python train_pretrain.py     # Run MLM pre-training (uses synthetic data by default)
python train_classify.py     # Run both classification tasks
python evaluate.py           # Run evaluation + generate all plots
```

---

## File-by-File Explanation

### 1. `config.py` — Central Configuration

**What it does:** Stores every hyperparameter and constant in one place. All other files import from here. Nothing is hardcoded elsewhere.

**Key constants:**

| Group | Variable | Value | Meaning |
|-------|----------|-------|---------|
| Dataset | `NUM_PARTICIPANTS` | 623 (synthetic) | Total subjects |
| Dataset | `NUM_AD` / `NUM_NC` | 338 / 285 | AD and normal control counts |
| Dataset | `GENE_SNP_COUNTS` | dict | SNPs per gene (e.g., APOE: 6, CD2AP: 333) |
| Tokenization | `K` | 4 | K-mer size |
| Tokenization | `VOCAB_SIZE` | 10,005 | 10^4 k-mer combos + 5 special tokens |
| Tokenization | `MAX_SEQ_LEN` | 336 | Max tokens per sequence (updated dynamically for real data) |
| SNPBERT | `BERT_HIDDEN_DIM` | 120 | Embedding/hidden dimension |
| SNPBERT | `BERT_NUM_LAYERS` | 12 | Transformer encoder layers |
| SNPBERT | `BERT_NUM_HEADS` | 12 | Self-attention heads |
| SNPBERT | `BERT_FF_DIM` | 480 | Feedforward inner dimension (4x hidden) |
| LSTM | `LSTM_HIDDEN_DIM` | 120 | LSTM hidden size (matches BERT) |
| Training | `MLM_EPOCHS` | 50 | Pre-training epochs |
| Training | `CLASSIFY_EPOCHS` | 30 | Classification epochs |
| Training | `NUM_FOLDS` | 5 | Cross-validation folds |

**Key functions:**
- `apply_fast_mode()` — Reduces layers to 4, epochs to 10, batch size to 16. For quick testing.
- `update_from_dataset(dataset)` — Dynamically updates `NUM_PARTICIPANTS`, `GENE_SNP_COUNTS`, and `MAX_SEQ_LEN` based on the actual loaded dataset. Called when using `--real` flag.

**Why it matters:** When we switch from synthetic to real data, gene sequences have different lengths. `update_from_dataset()` ensures the tokenizer pads to the correct `MAX_SEQ_LEN` and the rest of the pipeline uses the correct counts.

---

### 2. `data_generator.py` — Synthetic Data Generator

**What it does:** Creates fake SNP data that mimics the structure of real ADNI data. Used as a placeholder before we had real data access.

**How it works:**
1. For each of the 10 genes, creates a **base allele frequency profile** — a (num_snps, 10) probability matrix using a Dirichlet distribution. Each row sums to 1 and represents the probability of each diploid character (A-J) at that SNP position.
2. For **AD participants**, shifts the allele frequencies on key genes:
   - APOE: 20% shift (strongest AD risk gene)
   - BIN1: 12% shift
   - ABCA7: 10% shift
   - Other genes: 3% shift
3. For **NC participants**, uses the unshifted base frequencies.
4. Samples each participant's genotype sequence by drawing from these distributions.

**Key functions:**
- `generate_dataset(seed=42)` — Returns list of 623 participant dicts
- `save_dataset(participants, filename)` — Writes JSON to `data/` directory
- `load_dataset(filename)` — Reads JSON from `data/` directory. **Used by every other file to load data.**

**Output format (JSON):**
```json
{
  "id": "AD_0121",
  "label": 1,
  "ABCA7": "GBCCHB...",
  "APOE": "FICBEA",
  "BIN1": "JIIHDIE...",
  ...
}
```

Each gene value is a string of characters A-J where each character represents one diploid SNP genotype.

---

### 3. `prepare_real_data.py` — Real ADNI Data Preprocessor

**What it does:** Converts raw PLINK binary genotype files (.bed/.bim/.fam) + ADNI clinical CSV into the same JSON format that `load_dataset()` expects. Run this once before using `--real`.

**How it works (step by step):**

1. **Load BIM file** — The `.bim` file lists all SNPs on the array (chromosome, position, alleles). Filters out SNPs with missing alleles (coded as "0") and unknown position (chr=0).

2. **Load FAM file** — The `.fam` file lists all genotyped subjects with their PTID (patient ID like "067_S_0056").

3. **Load diagnoses** — Reads `Diagnostic Summary [ADNI1,GO,2,3,4].csv`. Finds each subject's earliest diagnosis. By default maps: DIAGNOSIS=1 -> label 0 (NC), DIAGNOSIS=3 -> label 1 (AD), excludes MCI (DIAGNOSIS=2). With `--include-mci`, MCI subjects are grouped with AD (label 1).

4. **Filter ancestry (optional)** — With `--european`, loads `Subject Demographics.csv` and keeps only subjects with PTRACCAT=5 (White). This is a simpler proxy for the paper's MDS-based European-ancestry clustering.

5. **Map genes to SNPs** — For each of the 10 genes, uses hardcoded GRCh37/hg19 genomic coordinates with +-50kb padding to find which SNPs on the array fall within that gene region.

6. **Read genotypes** — Uses `bed_reader.open_bed()` to read the binary .bed file. Extracts only the relevant SNPs for the matched subjects. Returns a numpy matrix of shape (n_subjects, n_snps) with values 0 (homozygous allele1), 1 (heterozygous), 2 (homozygous allele2), or NaN (missing).

7. **Quality control** — Removes SNPs with >5% missing data across subjects.

8. **Encode to diploid characters** — For each SNP:
   - Genotype 0 → (allele1, allele1) → sort alphabetically → look up in DIPLOID_MAP → character A-J
   - Genotype 1 → (allele1, allele2) → sort → look up
   - Genotype 2 → (allele2, allele2) → sort → look up
   - NaN → mode imputation (most common genotype at that position)

9. **Save JSON** — Produces `data/real_adni.json` in the exact same format as synthetic.

**Supported PLINK datasets:**
- `--plink omni` (default): Omni 2.5M array (2.4M SNPs, 812 subjects)
- `--plink adni1`: ADNI1 GWAS 620K array (620K SNPs, 757 subjects)

**Filtering options:**
- `--european`: Keep only European-ancestry subjects (PTRACCAT=5 from demographics CSV)
- `--include-mci`: Include MCI subjects, grouped with AD (label=1). Without this flag, MCI is excluded.
- Both can be combined: `--european --include-mci` gives ~758 subjects, closest to the paper's 623.

---

### 4. `tokenizer.py` — K-mer Tokenizer

**What it does:** Converts diploid-encoded strings (characters A-J) into integer token IDs that SNPBERT can process. This is analogous to how text is tokenized in NLP.

**How it works:**

1. **Character-to-integer mapping:** A=0, B=1, ..., J=9

2. **K-mer extraction:** Sliding window of size k=4, stride 1.
   - Input: "ABCDEFGH" (8 characters)
   - K-mers: ["ABCD", "BCDE", "CDEF", "DEFG", "EFGH"] (5 k-mers)
   - Number of k-mers = len(sequence) - k + 1

3. **K-mer to token ID:** Each k-mer is treated as a base-10 number, then offset by 5 (to skip special tokens).
   - "ABCD" → 0×1000 + 1×100 + 2×10 + 3 + 5 = 128
   - Token IDs range from 5 to 10,004

4. **Special tokens added:**
   - [CLS] (ID=2) prepended at start
   - [SEP] (ID=3) appended at end
   - [PAD] (ID=0) fills remaining positions up to MAX_SEQ_LEN

5. **Outputs:**
   - `token_ids`: list of integers [CLS, kmer1, kmer2, ..., SEP, PAD, PAD, ...]
   - `attention_mask`: list of 1s (real tokens) and 0s (padding)
   - `length`: number of real tokens (including CLS and SEP)

**Key functions:**
- `tokenize_sequence(diploid_str)` — Tokenize one gene sequence
- `tokenize_batch(sequences)` — Tokenize a list, return tensors
- `apply_mlm_masking(input_ids, attention_mask)` — Apply dynamic masking for pre-training:
  - 15% of tokens selected for masking
  - Of those: 80% → [MASK] token, 10% → random token, 10% → unchanged
  - Special tokens (CLS, SEP, PAD) are never masked
  - Returns `masked_ids` (input to model) and `labels` (targets, -100 for non-masked)

---

### 5. `snpbert.py` — SNPBERT Model (BERT for SNPs)

**What it does:** Implements the BERT encoder architecture specialized for SNP data. Produces contextual embeddings for each token in the input sequence.

**Three classes:**

#### `SNPBERTEmbeddings`
- **Token embedding:** Maps each token ID to a 120-dimensional vector. `nn.Embedding(10005, 120)`.
- **Position embedding:** Adds position information so the model knows token order. `nn.Embedding(512, 120)`.
- **LayerNorm + Dropout:** Normalizes and regularizes.
- **Forward:** Returns token_embedding + position_embedding for each position.

#### `SNPBERT` (the encoder)
- **TransformerEncoder:** 12 layers of `TransformerEncoderLayer`, each with:
  - **Multi-head self-attention** (12 heads): Every token attends to every other token. Computes attention weights = softmax(Q·K^T / sqrt(d)). Output = weighted sum of V vectors. This is how the model captures relationships between SNPs regardless of distance.
  - **Feedforward network:** Two linear layers (120 → 480 → 120) with GELU activation. Adds non-linear transformation capacity.
  - **LayerNorm + residual connections:** Stabilizes training.
- **Attention mask handling:** Converts our mask (1=real, 0=pad) to PyTorch format (True=ignore). Ensures padding tokens don't affect attention computations.
- **Output:** (batch, seq_len, 120) — a 120-dim contextual embedding for every token position.

#### `SNPBERTForMLM` (pre-training wrapper)
- Wraps SNPBERT + an MLM prediction head.
- **MLM head:** Linear(120→120) + GELU + LayerNorm + Linear(120→10005). Predicts the original token from context.
- **Loss:** CrossEntropyLoss with `ignore_index=-100` (only computes loss on masked positions).
- `get_encoder()` — Returns just the SNPBERT encoder (strips the MLM head). Used when loading pretrained weights for classification.

**Parameter count:** ~4.6M (full config) or ~3.2M (fast mode with 4 layers).

---

### 6. `lstm_model.py` — LSTM Embedder

**What it does:** Takes the sequence of token embeddings from SNPBERT (with CLS/SEP removed) and compresses them into a single fixed-size 120-dim vector — the **gene embedding**.

**How it works:**

1. **Input:** (batch, seq_len, 120) — SNPBERT token embeddings for one gene
2. **pack_padded_sequence:** Packs variable-length sequences so the LSTM doesn't process padding tokens. This is critical for efficiency and correctness.
3. **LSTM processing:** Single-layer LSTM with hidden_dim=120. Processes tokens sequentially left-to-right, updating its hidden state at each step.
4. **Output:** The final hidden state `h_T` of shape (batch, 120). This is the gene embedding.

**LSTM equations (what happens at each time step t):**
```
f_t = sigmoid(W_f · [h_{t-1}, x_t] + b_f)     # Forget gate: what to discard from memory
i_t = sigmoid(W_i · [h_{t-1}, x_t] + b_i)     # Input gate: what new info to store
o_t = sigmoid(W_o · [h_{t-1}, x_t] + b_o)     # Output gate: what to output
C_t = f_t * C_{t-1} + i_t * tanh(W_c · [h_{t-1}, x_t] + b_c)  # Cell state update
h_t = o_t * tanh(C_t)                           # Hidden state output
```

**Why LSTM instead of pooling?**
- Average pooling loses ordering information (treating "ABCD" same as "DCBA")
- Max pooling selects the strongest signal but discards everything else
- LSTM processes tokens sequentially, so the final hidden state naturally encodes the order. The paper's t-SNE plots show LSTM embeddings produce much better gene clusters than CLS, avg, or max pooling.

**Parameter count:** ~115K (small compared to SNPBERT).

---

### 7. `classifier.py` — Classification Models

**What it does:** Defines two classifiers that use SNPBERT + LSTM as their backbone.

#### `GeneClassifier` — 10-class gene classification

**Purpose:** Given a single gene sequence, predict which of the 10 genes it belongs to.

**Architecture:**
```
Input token IDs (batch, seq_len)
    ↓
SNPBERT → contextual embeddings (batch, seq_len, 120)
    ↓
Remove CLS & SEP tokens → (batch, seq_len-2, 120)
    ↓
LSTM → final hidden state = gene embedding (batch, 120)
    ↓
Dropout(0.1) + Linear(120 → 10) → logits (batch, 10)
```

**Forward pass outputs:** `(logits, gene_embedding)` — returns both the classification logits and the intermediate embedding (used for t-SNE visualization).

#### `ADClassifier` — Binary AD/NC classification

**Purpose:** Given ALL 10 gene sequences for one participant, predict AD (1) or NC (0).

**Architecture:**
```
Input: 10 gene sequences per participant (batch, 10, seq_len)
    ↓
For each gene i = 0..9:
    SNPBERT → remove CLS/SEP → LSTM → gene_embedding_i (batch, 120)
    ↓
Concatenate 10 embeddings → (batch, 1200)
    ↓
Dropout(0.5) + Linear(1200 → 64) + ReLU + Dropout(0.5) + Linear(64 → 2)
    ↓
logits (batch, 2)
```

**Regularization applied to AD classifier (to combat overfitting):**
- **Dropout increased** from 0.1 to 0.5 — aggressively zeros out neurons to prevent memorization
- **FC layer shrunk** from 256 to 64 hidden units — fewer parameters = less capacity to overfit
- **Class-weighted loss** — compensates for class imbalance (more NC than AD subjects)
- **Weight decay** increased from 0.01 to 0.05 — stronger L2 penalty on weights
- **Learning rate** reduced from 1e-4 to 5e-5 — slower learning, less prone to overfitting noisy patterns
- BERT is **frozen** during classification training. Only the LSTM and FC layers are trained. This prevents catastrophic forgetting of the pretrained representations.

---

### 8. `train_pretrain.py` — MLM Pre-training

**What it does:** Pre-trains SNPBERT using Masked Language Modeling on all gene sequences (unsupervised — no labels needed).

**How it works:**

1. **Load data:** All participants × 10 genes = 5,790 sequences (for real data with 579 subjects)
2. **Split:** 70% train, 10% validation (random split)
3. **Training loop (50 epochs):**
   - For each batch:
     - Tokenize sequences → token IDs
     - Apply **dynamic masking** (fresh random masks each epoch)
     - Feed masked tokens through SNPBERTForMLM
     - Loss = cross-entropy between predicted and original tokens at masked positions
     - Backpropagate, clip gradients to 1.0, optimizer step (AdamW, lr=1e-4)
   - Evaluate on validation set
   - Save checkpoint if validation loss improves

**Output:** `checkpoints/snpbert_pretrained_real.pt` containing:
- `model_state_dict` — Trained SNPBERT weights
- `optimizer_state_dict` — Optimizer state (for resuming)
- `epoch` — Best epoch number
- `val_loss` — Best validation loss
- `num_layers` — Number of transformer layers

**Why pre-train?** MLM teaches the model the "grammar" of genetic sequences — which k-mers tend to appear near each other — without needing labels. This produces better embeddings for downstream tasks than training from random initialization.

---

### 9. `train_classify.py` — Supervised Classification Training

**What it does:** Trains both the gene classifier and the AD/NC classifier using 5-fold stratified cross-validation.

**Two dataset classes:**

- `GeneClassificationDataset` — Each sample is one gene sequence + its gene label (0-9). For N participants × 10 genes = 10N samples (e.g., 758 participants = 7,580 samples). All gene sequences are padded to the same diploid length using characters sampled from each gene's frequency distribution, preventing the model from using sequence length as a classification shortcut.
- `ADClassificationDataset` — Each sample is one participant with all 10 gene sequences + AD/NC label. N samples.

**Training procedure (for both tasks):**

1. **5-fold stratified split:** Stratified by AD label to maintain class balance in each fold. Within each fold: ~70% train, ~10% val, ~20% test.
2. **Load pretrained BERT:** From the MLM checkpoint. Freeze its weights.
3. **Train for 30 epochs:**
   - Train on training set
   - Evaluate on validation set
   - Keep the model state with best validation accuracy
4. **Test:** Evaluate best model on held-out test set
5. **Repeat for all 5 folds**
6. **Report:** Mean accuracy ± standard deviation across folds

**Key functions:**
- `train_gene_classification(...)` — 10-class gene classification
- `train_ad_classification(...)` — Binary AD/NC classification (uses smaller batch size=8 due to higher memory usage — each sample has 10 sequences)

**Output:** `results/gene_classification_results.json` and `results/ad_classification_results.json` containing per-fold predictions, labels, and accuracies.

---

### 10. `evaluate.py` — Evaluation & Visualization

**What it does:** Generates all the plots and summary statistics.

**Outputs:**

1. **`tsne_comparison.png`** — 4-panel figure comparing embedding methods (Figure 2 from the paper):
   - Panel A: CLS token embeddings
   - Panel B: Average pooled embeddings
   - Panel C: Max pooled embeddings
   - Panel D: LSTM embeddings (the paper's method)
   - Each point = one gene sequence, colored by gene. Shows how LSTM produces tighter, more separable clusters.

2. **`tsne_ad_vs_nc.png`** — LSTM embeddings colored by AD (red) vs NC (blue). Shows whether the model separates disease groups.

3. **`confusion_matrix_gene.png`** — 10×10 normalized confusion matrix for gene classification. Aggregated across all 5 folds.

4. **`confusion_matrix_ad.png`** — 2×2 normalized confusion matrix for AD/NC classification.

5. **`gene_legend.png`** — Gene legend table (like Figure 2F from the paper) showing each gene's assigned color, name, chromosome, and SNP count.

6. **Accuracy summary table** — Printed to console.

**How embedding extraction works:**
- For each participant and each gene:
  - Tokenize the sequence
  - Run through SNPBERT (forward pass only, no gradient)
  - Extract embedding using the specified method:
    - `"cls"`: Take the first token's embedding (index 0)
    - `"avg"`: Average all token embeddings (respecting attention mask)
    - `"max"`: Take the element-wise maximum across all tokens
    - `"lstm"`: Run through the full GeneClassifier (BERT → LSTM), take the LSTM output
- Apply t-SNE (perplexity=30, 1000 iterations) to reduce 120-dim embeddings to 2D for plotting

---

### 11. `main.py` — CLI Entry Point

**What it does:** Orchestrates the entire pipeline. Parses command-line arguments and runs the appropriate steps in order.

**Flags:**
| Flag | Effect |
|------|--------|
| `--step all` | Run all 5 steps (default) |
| `--step generate` | Only generate synthetic data |
| `--step pretrain` | Only run MLM pre-training |
| `--step classify` | Run both gene + AD classification |
| `--step gene` | Only gene classification |
| `--step ad` | Only AD classification |
| `--step evaluate` | Only evaluation + plots |
| `--fast` | Reduce to 4 BERT layers, 10 epochs |
| `--real` | Use `data/real_adni.json` instead of synthetic |
| `--device cuda/cpu` | Override device auto-detection |

**When `--real` is used:**
1. Loads `data/real_adni.json`
2. Calls `config.update_from_dataset()` to adjust MAX_SEQ_LEN and counts
3. Uses a separate checkpoint file (`snpbert_pretrained_real.pt`) so synthetic and real checkpoints don't conflict
4. Skips the "generate synthetic data" step
5. Passes the data filename through to all training and evaluation functions

**Carbon tracking:** Uses [CodeCarbon](https://codecarbon.io/) (`EmissionsTracker`) to measure CO2 emissions for the entire run. Starts tracking before step 1 and stops after the last step. Prints total kg CO2eq and saves detailed breakdown to `results/emissions.csv`.

---

## Data Flow Diagram

```
                    prepare_real_data.py
                    (run once, offline)
                           |
PLINK .bed/.bim/.fam  ─────┘
Diagnostic CSV  ───────────┘
                           |
                           v
                    data/real_adni.json
                           |
          ┌────────────────┼────────────────┐
          v                v                v
   train_pretrain.py  train_classify.py  evaluate.py
          |                |                |
          v                v                v
   checkpoints/       results/*.json   results/*.png
   snpbert_pretrained_real.pt
```

**Pipeline order:**
1. `prepare_real_data.py` → produces `real_adni.json`
2. `train_pretrain.py` → produces pretrained checkpoint
3. `train_classify.py` → loads checkpoint, produces results JSON
4. `evaluate.py` → loads checkpoint + results, produces plots

---

## File Dependency Graph

```
config.py ← (imported by everything)
    ↑
data_generator.py ← (load_dataset used by train_pretrain, train_classify, evaluate)
    ↑
tokenizer.py ← (used by train_pretrain, train_classify, evaluate)
    ↑
snpbert.py ← (used by classifier, train_pretrain, train_classify, evaluate)
    ↑
lstm_model.py ← (used by classifier)
    ↑
classifier.py ← (used by train_classify, evaluate)
    ↑
train_pretrain.py ← (called by main.py)
train_classify.py ← (called by main.py)
evaluate.py ← (called by main.py)
    ↑
main.py ← (entry point)

prepare_real_data.py ← (standalone, run separately)
```
