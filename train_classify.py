"""
Supervised classification training with 5-fold cross-validation.

Task 1: Gene Classification (10-class) - which gene does a sequence belong to?
Task 2: AD/NC Classification (binary) - predict Alzheimer's vs Normal Control.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from config import (
    BATCH_SIZE, CLASSIFY_EPOCHS, CLASSIFY_LR, CLASSIFY_WEIGHT_DECAY,
    GENE_NAMES, GENE_SNP_COUNTS, NUM_GENES, NUM_FOLDS, SEED,
    CHECKPOINT_DIR, RESULTS_DIR, BERT_NUM_LAYERS,
    BERT_HIDDEN_DIM, MAX_SEQ_LEN
)
from data_generator import load_dataset
from tokenizer import tokenize_sequence
from snpbert import SNPBERT, SNPBERTForMLM
from classifier import GeneClassifier, ADClassifier


# ── Datasets ───────────────────────────────────────────────────────────────

class GeneClassificationDataset(Dataset):
    """Each sample is a single gene sequence with its gene label (0-9).

    All gene sequences are padded to the same diploid length (max across all
    genes) using characters sampled from each gene's frequency distribution.
    This prevents the model from using sequence length as a shortcut.
    """

    def __init__(self, participants, gene_names=GENE_NAMES):
        # Find the max diploid sequence length across all genes
        max_diploid_len = max(len(participants[0][gene]) for gene in gene_names)

        # Compute per-gene character frequency distributions for realistic padding
        rng = np.random.default_rng(SEED)
        gene_char_freqs = {}
        for gene in gene_names:
            all_chars = "".join(p[gene] for p in participants)
            chars, counts = np.unique(list(all_chars), return_counts=True)
            freqs = counts / counts.sum()
            gene_char_freqs[gene] = (chars, freqs)

        self.samples = []
        for p in participants:
            for gi, gene in enumerate(gene_names):
                seq = p[gene]
                # Pad to max length with characters from gene's own distribution
                if len(seq) < max_diploid_len:
                    pad_len = max_diploid_len - len(seq)
                    chars, freqs = gene_char_freqs[gene]
                    pad_chars = rng.choice(chars, size=pad_len, p=freqs)
                    seq = seq + "".join(pad_chars)
                ids, mask, length = tokenize_sequence(seq)
                self.samples.append({
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long),
                    "length": length,
                    "gene_label": gi,
                    "ad_label": p["label"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s["input_ids"], s["attention_mask"], s["length"], s["gene_label"]


class ADClassificationDataset(Dataset):
    """Each sample is one participant with all 10 gene sequences."""

    def __init__(self, participants, gene_names=GENE_NAMES):
        self.samples = []
        for p in participants:
            gene_ids_list = []
            gene_mask_list = []
            gene_len_list = []
            for gene in gene_names:
                ids, mask, length = tokenize_sequence(p[gene])
                gene_ids_list.append(ids)
                gene_mask_list.append(mask)
                gene_len_list.append(length)
            self.samples.append({
                "gene_input_ids": torch.tensor(gene_ids_list, dtype=torch.long),
                "gene_attention_masks": torch.tensor(gene_mask_list, dtype=torch.long),
                "gene_lengths": torch.tensor(gene_len_list, dtype=torch.long),
                "label": p["label"],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s["gene_input_ids"], s["gene_attention_masks"], s["gene_lengths"], s["label"]


# ── Training helpers ───────────────────────────────────────────────────────

def load_pretrained_bert(checkpoint_path, device, num_layers=None):
    """Load a pre-trained SNPBERT encoder from an MLM checkpoint."""
    num_layers = num_layers or BERT_NUM_LAYERS
    mlm_model = SNPBERTForMLM(num_layers=num_layers)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mlm_model.load_state_dict(checkpoint["model_state_dict"])
    return mlm_model.get_encoder()


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        if len(batch) == 4:
            # Gene classification
            input_ids, attn_mask, lengths, labels = batch
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            logits, _ = model(input_ids, attn_mask, lengths)
        else:
            raise ValueError("Unexpected batch format")

        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        if len(batch) == 4:
            input_ids, attn_mask, lengths, labels = batch
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            logits, _ = model(input_ids, attn_mask, lengths)
        else:
            raise ValueError("Unexpected batch format")

        loss = loss_fn(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


def train_ad_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for gene_ids, gene_masks, gene_lens, labels in loader:
        gene_ids = gene_ids.to(device)
        gene_masks = gene_masks.to(device)
        gene_lens = gene_lens.to(device)
        labels = labels.to(device)

        logits = model(gene_ids, gene_masks, gene_lens)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_ad(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for gene_ids, gene_masks, gene_lens, labels in loader:
        gene_ids = gene_ids.to(device)
        gene_masks = gene_masks.to(device)
        gene_lens = gene_lens.to(device)
        labels = labels.to(device)

        logits = model(gene_ids, gene_masks, gene_lens)
        loss = loss_fn(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


# ── Main training functions ────────────────────────────────────────────────

def train_gene_classification(pretrained_path=None, epochs=None, batch_size=None,
                               num_layers=None, device=None, freeze_bert=True,
                               data_filename=None):
    """Train gene classifier with 5-fold CV."""
    epochs = epochs or CLASSIFY_EPOCHS
    batch_size = batch_size or BATCH_SIZE
    num_layers = num_layers or BERT_NUM_LAYERS

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    participants = load_dataset(data_filename) if data_filename else load_dataset()
    n = len(participants)

    # Create labels for stratification (use participant AD label)
    labels = np.array([p["label"] for p in participants])

    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []

    for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros(n), labels)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{NUM_FOLDS}")
        print(f"{'='*50}")

        # Further split train_val into train and val
        n_tv = len(train_val_idx)
        val_size = int(n_tv * 0.125)  # ~10% of total
        train_idx = train_val_idx[val_size:]
        val_idx = train_val_idx[:val_size]

        train_parts = [participants[i] for i in train_idx]
        val_parts = [participants[i] for i in val_idx]
        test_parts = [participants[i] for i in test_idx]

        train_ds = GeneClassificationDataset(train_parts)
        val_ds = GeneClassificationDataset(val_parts)
        test_ds = GeneClassificationDataset(test_parts)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        test_loader = DataLoader(test_ds, batch_size=batch_size)

        # Load pre-trained BERT or create fresh
        if pretrained_path and os.path.exists(pretrained_path):
            bert = load_pretrained_bert(pretrained_path, device, num_layers)
            print("Loaded pre-trained SNPBERT")
        else:
            bert = SNPBERT(num_layers=num_layers)
            print("Using randomly initialized SNPBERT")

        model = GeneClassifier(snpbert=bert, freeze_bert=freeze_bert).to(device)
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=CLASSIFY_LR, weight_decay=CLASSIFY_WEIGHT_DECAY
        )
        loss_fn = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, loss_fn, device)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch}: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate on test set with best model
        if best_state:
            model.load_state_dict(best_state)
            model.to(device)
        test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, loss_fn, device)
        print(f"  Fold {fold+1} Test Accuracy: {test_acc:.4f}")
        fold_results.append({
            "fold": fold + 1,
            "test_acc": test_acc,
            "test_preds": test_preds,
            "test_labels": test_labels,
        })

    # Summary
    accs = [r["test_acc"] for r in fold_results]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    print(f"\nGene Classification: {mean_acc:.4f} +/- {std_acc:.4f}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_path = os.path.join(RESULTS_DIR, "gene_classification_results.json")
    save_results = {
        "task": "gene_classification",
        "mean_accuracy": float(mean_acc),
        "std_accuracy": float(std_acc),
        "folds": [{"fold": r["fold"], "test_acc": r["test_acc"],
                   "test_preds": r["test_preds"], "test_labels": r["test_labels"]}
                  for r in fold_results],
    }
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2)

    return fold_results


def train_ad_classification(pretrained_path=None, epochs=None, batch_size=None,
                             num_layers=None, device=None, freeze_bert=True,
                             data_filename=None):
    """Train AD/NC classifier with 5-fold CV."""
    epochs = epochs or CLASSIFY_EPOCHS
    batch_size = batch_size or min(BATCH_SIZE, 8)  # smaller batch for memory
    num_layers = num_layers or BERT_NUM_LAYERS

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    participants = load_dataset(data_filename) if data_filename else load_dataset()
    n = len(participants)
    labels = np.array([p["label"] for p in participants])

    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []

    for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros(n), labels)):
        print(f"\n{'='*50}")
        print(f"AD Classification - Fold {fold + 1}/{NUM_FOLDS}")
        print(f"{'='*50}")

        n_tv = len(train_val_idx)
        val_size = int(n_tv * 0.125)
        train_idx = train_val_idx[val_size:]
        val_idx = train_val_idx[:val_size]

        train_parts = [participants[i] for i in train_idx]
        val_parts = [participants[i] for i in val_idx]
        test_parts = [participants[i] for i in test_idx]

        train_ds = ADClassificationDataset(train_parts)
        val_ds = ADClassificationDataset(val_parts)
        test_ds = ADClassificationDataset(test_parts)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        test_loader = DataLoader(test_ds, batch_size=batch_size)

        if pretrained_path and os.path.exists(pretrained_path):
            bert = load_pretrained_bert(pretrained_path, device, num_layers)
        else:
            bert = SNPBERT(num_layers=num_layers)

        model = ADClassifier(snpbert=bert, freeze_bert=freeze_bert).to(device)
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=5e-5, weight_decay=0.05
        )
        # Class-weighted loss to handle imbalance (more NC than AD)
        train_labels = np.array([p["label"] for p in train_parts])
        n_ad_train = (train_labels == 1).sum()
        n_nc_train = (train_labels == 0).sum()
        weight_nc = len(train_labels) / (2.0 * max(n_nc_train, 1))
        weight_ad = len(train_labels) / (2.0 * max(n_ad_train, 1))
        class_weights = torch.tensor([weight_nc, weight_ad], dtype=torch.float32).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)

        best_val_acc = 0.0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_ad_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val_loss, val_acc, _, _ = evaluate_ad(model, val_loader, loss_fn, device)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch}: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state:
            model.load_state_dict(best_state)
            model.to(device)
        test_loss, test_acc, test_preds, test_labels = evaluate_ad(model, test_loader, loss_fn, device)
        print(f"  Fold {fold+1} Test Accuracy: {test_acc:.4f}")
        fold_results.append({
            "fold": fold + 1,
            "test_acc": test_acc,
            "test_preds": test_preds,
            "test_labels": test_labels,
        })

    accs = [r["test_acc"] for r in fold_results]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    print(f"\nAD Classification: {mean_acc:.4f} +/- {std_acc:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_path = os.path.join(RESULTS_DIR, "ad_classification_results.json")
    save_results = {
        "task": "ad_classification",
        "mean_accuracy": float(mean_acc),
        "std_accuracy": float(std_acc),
        "folds": [{"fold": r["fold"], "test_acc": r["test_acc"],
                   "test_preds": r["test_preds"], "test_labels": r["test_labels"]}
                  for r in fold_results],
    }
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2)

    return fold_results


if __name__ == "__main__":
    ckpt = os.path.join(CHECKPOINT_DIR, "snpbert_pretrained.pt")
    print("=== Gene Classification ===")
    train_gene_classification(pretrained_path=ckpt)
    print("\n=== AD/NC Classification ===")
    train_ad_classification(pretrained_path=ckpt)
