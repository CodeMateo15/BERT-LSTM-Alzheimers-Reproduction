# SNPBERT-LSTM: Genomic Data Representation for Alzheimer's Disease Classification

Re-implementation of ["Enhancing Genomic Data Representation Through BERT-LSTM Hybrid Architecture"](https://doi.org/10.1109/ACCESS.2025.3560282) (Kim et al., IEEE Access 2025) for CS 4100 Research-Intensive Pathway at Northeastern University.

## Overview

This project implements a hybrid BERT-LSTM architecture for encoding SNP (Single Nucleotide Polymorphism) genotype data into fixed-size gene embeddings, applied to Alzheimer's Disease (AD) classification using the ADNI dataset.

**Pipeline:**
1. Diploid SNP sequences are encoded as characters A-J and tokenized into overlapping k-mers (k=4)
2. SNPBERT (a BERT model) is pre-trained via Masked Language Modeling on all gene sequences
3. An LSTM compresses SNPBERT's token embeddings into fixed-size gene embeddings
4. Gene embeddings are used for 10-class gene classification and binary AD/NC classification

## Results

| Task | Paper | Our Implementation |
|------|-------|--------------------|
| Gene Classification (10-class) | 82.00% | 99.84% |
| AD/NC Classification (binary) | 69.24% | 65.83% |

### AD Classification -- Systematic Improvements

| Step | Subjects | SNPs/gene | AD Accuracy |
|------|----------|-----------|-------------|
| ADNI1 620K array | 394 | 31-71 | 52.28% |
| Omni 2.5M array | 579 | 61-180 | 57.34% |
| + Regularization | 579 | 61-180 | 57.17% |
| + European filter + MCI | 758 | 61-180 | **65.83%** |
| Paper (with imputation) | 623 | 6-333 | 69.24% |

**Gene classification** achieves 99.84% because each gene has distinct allele frequency patterns on our array. Even after padding all sequences to the same length, accuracy stays near-perfect. The paper's 82% came from imputed data where gene pairs like BIN1 (252 SNPs) and CR1 (253 SNPs) had very similar patterns, causing genuine confusion.

**AD classification** gap of 3.4% is primarily due to the missing imputation step. The paper imputed raw array SNPs to 4.6M variants using Michigan Imputation Server; we use raw array genotypes (~120 SNPs/gene vs the paper's ~300+). Regularization was applied to fix overfitting (train-val gap reduced from 35% to 3%).

### Regularization Applied

| Technique | Used |
|-----------|--------|
| Dropout | 0.5 |
| Weight decay | 0.05 |
| FC layer | 1200->64->2 |
| Loss | Class-weighted |
| Learning rate | 5e-5 |
| Train-val gap | ~3% (healthy) |

## Project Structure

```
├── config.py              # Hyperparameters and constants
├── prepare_real_data.py   # PLINK -> JSON preprocessing for real ADNI data
├── data_generator.py      # Synthetic data generator (placeholder)
├── tokenizer.py           # Diploid encoding + k-mer tokenization
├── snpbert.py             # SNPBERT (BERT encoder for SNP sequences)
├── lstm_model.py          # LSTM embedder (compresses tokens to gene embedding)
├── classifier.py          # Gene classifier (10-class) + AD/NC classifier
├── train_pretrain.py      # MLM pre-training loop
├── train_classify.py      # Supervised classification with 5-fold CV
├── evaluate.py            # t-SNE visualization, confusion matrices, metrics
├── main.py                # CLI entry point
├── requirements.txt       # Dependencies
├── PRESENTATION_GUIDE.md  # Presentation plan and Q&A preparation
├── CODE_GUIDE.md          # Detailed explanation of each file
├── data/                  # PLINK files, CSVs, and generated JSON datasets
├── checkpoints/           # Saved model weights
└── results/               # Classification results and plots
```

## Setup

```bash
pip install -r requirements.txt
```

### Dependencies
- Python 3.10+
- PyTorch >= 2.0
- numpy, scikit-learn, matplotlib, seaborn, tqdm
- bed-reader (for reading PLINK binary files)
- pandas (for CSV handling)

## Usage

### Prepare Real ADNI Data (run once)

Requires ADNI PLINK files and clinical CSVs in `data/`.

```bash
# Recommended: European ancestry + MCI included (closest to paper)
python prepare_real_data.py --european --include-mci

# Default: Omni 2.5M array, +-50kb gene padding, no filters
python prepare_real_data.py

# European-ancestry filter only (excludes MCI)
python prepare_real_data.py --european

# Include MCI subjects grouped with AD
python prepare_real_data.py --include-mci

# Use ADNI1 620K array instead
python prepare_real_data.py --plink adni1

# Custom gene region padding
python prepare_real_data.py --padding 100000
```

### Run Full Pipeline

```bash
# Full pipeline with real ADNI data (recommended)
python main.py --step all --real

# Fast mode (4 BERT layers, 10 epochs) for quick testing
python main.py --step all --real --fast

# Full pipeline with synthetic data
python main.py --step all
```

### Run Individual Steps

```bash
python main.py --step generate         # Generate synthetic data
python main.py --step pretrain --real   # MLM pre-training
python main.py --step classify --real   # Both classification tasks
python main.py --step gene --real       # Gene classification only
python main.py --step ad --real         # AD/NC classification only
python main.py --step evaluate --real   # Generate plots and metrics
```

### Additional Options

```bash
python main.py --device cpu             # Force CPU
python main.py --step all --real --fast  # Quick test on real data
```

## Architecture

### SNPBERT (Pre-training)
- BERT-base: 12 transformer layers, 12 attention heads, hidden dim 120
- Vocabulary: 10,005 tokens (10,000 k-mer combinations + 5 special tokens)
- Pre-trained with Masked Language Modeling (15% masking rate)
- ~4.6M parameters

### LSTM Embedder
- Single-layer LSTM, hidden dim 120
- Input: SNPBERT token embeddings (CLS/SEP removed)
- Output: final hidden state as 120-dim gene embedding

### Classifiers
- **Gene classifier:** LSTM embedding -> Dropout(0.1) -> Linear(120, 10)
- **AD classifier:** Concatenate 10 gene embeddings (1200-dim) -> Dropout(0.5) -> Linear(1200, 64) -> ReLU -> Dropout(0.5) -> Linear(64, 2)
- BERT is frozen during classification; only LSTM + FC layers are trained

## Data

### Real ADNI Data
- **Source:** Alzheimer's Disease Neuroimaging Initiative (ADNI)
- **Genotyping array:** Illumina Omni 2.5M BeadChip (2.4M SNPs, 812 subjects)
- **Subjects:** 758 after European-ancestry filter + MCI inclusion (497 AD+MCI, 261 NC)
- **Genes:** 10 AD-associated genes from AlzGene meta-analysis
- **Per-gene SNP counts:** ABCA7(126), APOE(91), BIN1(180), CLU(154), CR1(134), PICALM(132), MS4A6A(61), CD33(99), MS4A4E(74), CD2AP(165)
- **Gene coordinates:** GRCh37/hg19 with +-50kb padding
- **Preprocessing:** European ancestry filter (PTRACCAT=5), MCI grouped with AD, SNP QC (>5% missingness removed), mode imputation for remaining NaN

### Synthetic Data
- 623 participants (338 AD, 285 NC) with artificially injected AD signal
- Used as placeholder during development before ADNI data access

## Outputs

### Checkpoints
- `checkpoints/snpbert_pretrained_real.pt` -- Pre-trained SNPBERT weights

### Results
- `results/gene_classification_results.json` -- Per-fold gene classification accuracy
- `results/ad_classification_results.json` -- Per-fold AD/NC classification accuracy
- `results/tsne_comparison.png` -- 4-panel t-SNE comparison (CLS, avg, max, LSTM)
- `results/tsne_ad_vs_nc.png` -- LSTM embeddings colored by AD/NC status
- `results/confusion_matrix_gene.png` -- 10x10 gene classification confusion matrix
- `results/confusion_matrix_ad.png` -- 2x2 AD/NC confusion matrix
- `results/gene_legend.png` -- Gene legend table with colors, chromosome, and SNP counts

## Carbon Emissions

Training was tracked using [CodeCarbon](https://codecarbon.io/) to measure the environmental impact of the compute.

| Run | Duration | CO2eq (kg) | Total Energy | Cost | Equivalent to |
|-----|----------|------------|--------------|------|---------------|
| Full pipeline (`--step all --real`) | 1.24 hours | 0.036 kg | 0.10 kWh | $0.03 USD | 0.30 km (0.19 miles) driving |

Emissions log saved to `results/emissions.csv`.

---

## Differences from Paper

| Aspect | Paper | Our Implementation |
|--------|-------|--------------------|
| Imputation | Michigan Imputation Server (4.6M SNPs) | Raw array genotypes only |
| Array | Not specified | Omni 2.5M |
| SNPs per gene | 6-333 | 61-180 |
| Subjects | 623 (338 AD, 285 NC) | 758 (497 AD+MCI, 261 NC) |
| MCI subjects | Not specified | Included, grouped with AD |
| Ancestry filter | MDS-based European clustering | Demographics-based (PTRACCAT=White) |
| Regularization | Not described | Dropout 0.5, weight decay 0.05, class-weighted loss |
| Gene classification | 82.00% | 99.84% |
| AD classification | 69.24% | 65.83% |

## Issues and Public Posting

Data cannot be published for privacy reasons, so for someone to run this they must get approval and collection from ADNI. Also use the Michigan Imputation Server so as not to get Gene and AD classification overfitting.

## References

- Kim, K.H., Kim, M., Kim, S., & Lee, J.-M. (2025). Enhancing Genomic Data Representation Through BERT-LSTM Hybrid Architecture. IEEE Access, 13, 76497-76506. DOI: 10.1109/ACCESS.2025.3560282
- ADNI: https://adni.loni.usc.edu/

## License

This is an academic re-implementation for educational purposes. The original paper is published under CC BY 4.0.
