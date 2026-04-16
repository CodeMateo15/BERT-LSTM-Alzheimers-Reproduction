"""
Evaluation and visualization for SNPBERT-LSTM results.

Generates:
- t-SNE plots of gene embeddings (CLS, avg-pool, max-pool, LSTM)
- Confusion matrix for gene classification
- Accuracy comparison table
- Training loss curves
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    GENE_NAMES, NUM_GENES, RESULTS_DIR, CHECKPOINT_DIR,
    BERT_NUM_LAYERS, BERT_HIDDEN_DIM, MAX_SEQ_LEN, BATCH_SIZE, SEED
)
from data_generator import load_dataset
from tokenizer import tokenize_sequence
from snpbert import SNPBERT, SNPBERTForMLM
from lstm_model import LSTMEmbedder
from classifier import GeneClassifier

# Custom gene colors
GENE_COLORS = {
    "ABCA7":  "gold",
    "APOE":   "red",
    "BIN1":   "blue",
    "CLU":    "green",
    "CR1":    "darkorange",
    "PICALM": "deeppink",
    "MS4A6A": "purple",
    "CD33":   "cyan",
    "MS4A4E": "black",
    "CD2AP":  "olive",
}


# ── Embedding extraction ───────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(participants, model, device, method="lstm"):
    """Extract gene embeddings for all participants.

    Args:
        participants: List of participant dicts.
        model: GeneClassifier (has bert + lstm).
        device: torch device.
        method: 'lstm', 'cls', 'avg', 'max'

    Returns:
        embeddings: np.array of shape (num_samples, hidden_dim)
        gene_labels: np.array of shape (num_samples,) gene index 0-9
        ad_labels: np.array of shape (num_samples,) 0=NC, 1=AD
    """
    model.eval()
    all_embeddings = []
    all_gene_labels = []
    all_ad_labels = []

    for p in participants:
        for gi, gene in enumerate(GENE_NAMES):
            ids, mask, length = tokenize_sequence(p[gene])
            input_ids = torch.tensor([ids], dtype=torch.long).to(device)
            attention_mask = torch.tensor([mask], dtype=torch.long).to(device)
            lengths = torch.tensor([length], dtype=torch.long).to(device)

            if method == "lstm":
                _, emb = model(input_ids, attention_mask, lengths)
                all_embeddings.append(emb.cpu().numpy().squeeze())
            else:
                seq_out = model.bert(input_ids, attention_mask)
                if method == "cls":
                    emb = seq_out[:, 0, :]  # CLS token
                elif method == "avg":
                    # Average pool (excluding padding)
                    mask_exp = attention_mask.unsqueeze(-1).float()
                    emb = (seq_out * mask_exp).sum(dim=1) / mask_exp.sum(dim=1)
                elif method == "max":
                    seq_out[attention_mask == 0] = -1e9
                    emb, _ = seq_out.max(dim=1)
                all_embeddings.append(emb.cpu().numpy().squeeze())

            all_gene_labels.append(gi)
            all_ad_labels.append(p["label"])

    return (
        np.array(all_embeddings),
        np.array(all_gene_labels),
        np.array(all_ad_labels),
    )


# ── Visualization ──────────────────────────────────────────────────────────

def plot_tsne_comparison(participants, model, device, save_dir=None):
    """Generate t-SNE plots comparing different embedding methods (Figure 2 from paper)."""
    save_dir = save_dir or RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    methods = ["cls", "avg", "max", "lstm"]
    titles = [
        "A: CLS Token Embeddings",
        "B: Average Pooled Embeddings",
        "C: Max Pooled Embeddings",
        "D: LSTM Embeddings (Ours)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, (method, title) in enumerate(zip(methods, titles)):
        print(f"Extracting {method} embeddings...")
        embs, gene_labels, _ = extract_embeddings(participants, model, device, method)

        print(f"Running t-SNE for {method}...")
        tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, max_iter=1000)
        coords = tsne.fit_transform(embs)

        ax = axes[i]
        for gi, gene in enumerate(GENE_NAMES):
            mask = gene_labels == gi
            ax.scatter(coords[mask, 0], coords[mask, 1],
                      c=GENE_COLORS[gene], label=gene, s=8, alpha=0.6)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

    # Add shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("t-SNE Visualization of Gene Embeddings\n"
                 "(Comparison of Embedding Methods)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    path = os.path.join(save_dir, "tsne_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_tsne_ad(participants, model, device, save_dir=None):
    """t-SNE colored by AD/NC status."""
    save_dir = save_dir or RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    embs, _, ad_labels = extract_embeddings(participants, model, device, "lstm")

    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, max_iter=1000)
    coords = tsne.fit_transform(embs)

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, name, color in [(1, "AD", "red"), (0, "NC", "blue")]:
        mask = ad_labels == label
        ax.scatter(coords[mask, 0], coords[mask, 1],
                  c=color, label=name, s=8, alpha=0.5)
    ax.set_title("t-SNE of LSTM Gene Embeddings (AD vs NC)", fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()

    path = os.path.join(save_dir, "tsne_ad_vs_nc.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_confusion_matrix(results_path, save_dir=None):
    """Plot confusion matrix from saved classification results."""
    save_dir = save_dir or RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    with open(results_path, "r") as f:
        results = json.load(f)

    # Aggregate predictions across all folds
    all_preds = []
    all_labels = []
    for fold in results.get("folds", []):
        if "test_preds" in fold:
            all_preds.extend(fold["test_preds"])
            all_labels.extend(fold["test_labels"])

    if not all_preds:
        print("No predictions found in results file")
        return

    task = results.get("task", "classification")
    if task == "gene_classification":
        labels_list = GENE_NAMES
        title = "Gene Classification Confusion Matrix"
        filename = "confusion_matrix_gene.png"
    else:
        labels_list = ["NC", "AD"]
        title = "AD/NC Classification Confusion Matrix"
        filename = "confusion_matrix_ad.png"

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8) if task == "gene_classification" else (6, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels_list, yticklabels=labels_list, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=12, fontweight="bold")

    path = os.path.join(save_dir, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_gene_legend(participants, save_dir=None):
    """Generate a gene legend table (like Figure 2F from the paper).

    Shows gene name, chromosome, SNP count, and assigned color.
    """
    save_dir = save_dir or RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    # Gene info: chromosome
    gene_chroms = {
        "ABCA7": "19", "APOE": "19", "BIN1": "2", "CLU": "8",
        "CR1": "1", "PICALM": "11", "MS4A6A": "11", "CD33": "19",
        "MS4A4E": "11", "CD2AP": "6",
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")

    # Build table data
    col_labels = ["Color", "Gene", "Chr", "SNPs"]
    cell_text = []
    for gi, gene in enumerate(GENE_NAMES):
        snp_count = len(participants[0][gene]) if participants else 0
        cell_text.append(["", gene, f"chr{gene_chroms[gene]}", str(snp_count)])

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.12, 0.30, 0.18, 0.15],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#4472C4")
        cell.set_text_props(color="white", fontweight="bold")

    # Color the "Color" column cells with the gene color
    for i, gene in enumerate(GENE_NAMES):
        table[i + 1, 0].set_facecolor(GENE_COLORS[gene])

    # Alternating row shading for readability
    for i in range(len(GENE_NAMES)):
        for j in range(1, len(col_labels)):
            if i % 2 == 0:
                table[i + 1, j].set_facecolor("#F2F2F2")

    ax.set_title("Gene Legend", fontsize=14, fontweight="bold", pad=20)

    path = os.path.join(save_dir, "gene_legend.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def generate_accuracy_table(save_dir=None):
    """Print and save accuracy comparison table."""
    save_dir = save_dir or RESULTS_DIR

    gene_path = os.path.join(save_dir, "gene_classification_results.json")
    ad_path = os.path.join(save_dir, "ad_classification_results.json")

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for path, name in [(gene_path, "Gene Classification"), (ad_path, "AD/NC Classification")]:
        if os.path.exists(path):
            with open(path, "r") as f:
                r = json.load(f)
            print(f"\n{name}:")
            print(f"  Mean Accuracy: {r['mean_accuracy']:.4f} +/- {r['std_accuracy']:.4f}")
            for fold in r["folds"]:
                print(f"    Fold {fold['fold']}: {fold['test_acc']:.4f}")
        else:
            print(f"\n{name}: results not found")


# ── Main ───────────────────────────────────────────────────────────────────

def run_evaluation(num_layers=None, device=None, data_filename=None,
                   checkpoint_name=None):
    """Run all evaluation and visualization."""
    num_layers = num_layers or BERT_NUM_LAYERS
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    participants = load_dataset(data_filename) if data_filename else load_dataset()

    # Use a subset for t-SNE (faster)
    np.random.seed(SEED)
    subset_idx = np.random.choice(len(participants), size=min(200, len(participants)), replace=False)
    subset = [participants[i] for i in subset_idx]

    # Load pre-trained model for embedding extraction
    ckpt_name = checkpoint_name or "snpbert_pretrained.pt"
    ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)
    if os.path.exists(ckpt_path):
        bert = SNPBERT(num_layers=num_layers)
        mlm = SNPBERTForMLM(num_layers=num_layers)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mlm.load_state_dict(ckpt["model_state_dict"])
        bert = mlm.get_encoder()
    else:
        print("No pre-trained checkpoint found, using random weights")
        bert = SNPBERT(num_layers=num_layers)

    model = GeneClassifier(snpbert=bert).to(device)

    # t-SNE visualizations
    print("\n--- t-SNE Comparison (Figure 2 from paper) ---")
    plot_tsne_comparison(subset, model, device)

    print("\n--- t-SNE AD vs NC ---")
    plot_tsne_ad(subset, model, device)

    # Confusion matrices
    gene_results_path = os.path.join(RESULTS_DIR, "gene_classification_results.json")
    ad_results_path = os.path.join(RESULTS_DIR, "ad_classification_results.json")

    if os.path.exists(gene_results_path):
        plot_confusion_matrix(gene_results_path)
    if os.path.exists(ad_results_path):
        plot_confusion_matrix(ad_results_path)

    # Gene legend
    print("\n--- Gene Legend ---")
    plot_gene_legend(participants)

    # Summary table
    generate_accuracy_table()


if __name__ == "__main__":
    run_evaluation()
