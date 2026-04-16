"""
MLM pre-training script for SNPBERT.

Pre-trains SNPBERT on all gene sequences using Masked Language Modeling.
Dynamic masking: 15% of tokens masked (80% -> [MASK], 10% -> random, 10% -> keep).
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from config import (
    BATCH_SIZE, MLM_EPOCHS, MLM_LR, MLM_WEIGHT_DECAY,
    GENE_NAMES, CHECKPOINT_DIR, SEED, BERT_NUM_LAYERS,
    BERT_HIDDEN_DIM, BERT_NUM_HEADS, BERT_FF_DIM, BERT_DROPOUT,
    TRAIN_RATIO, VAL_RATIO
)
from data_generator import load_dataset
from tokenizer import tokenize_sequence, apply_mlm_masking
from snpbert import SNPBERTForMLM


class GeneSequenceDataset(Dataset):
    """Dataset of tokenized gene sequences for MLM pre-training."""

    def __init__(self, participants, gene_names=GENE_NAMES):
        self.sequences = []
        for p in participants:
            for gene in gene_names:
                self.sequences.append(p[gene])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        token_ids, attention_mask, length = tokenize_sequence(seq)
        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def train_mlm(data_path=None, epochs=None, lr=None, batch_size=None,
              num_layers=None, device=None, checkpoint_name=None):
    """Run MLM pre-training.

    Args:
        data_path: Path to synthetic_adni.json (uses default if None).
        epochs: Number of training epochs (uses config default if None).
        lr: Learning rate.
        batch_size: Batch size.
        num_layers: Override BERT_NUM_LAYERS.
        device: 'cuda' or 'cpu'.

    Returns:
        Path to saved checkpoint.
    """
    epochs = epochs or MLM_EPOCHS
    lr = lr or MLM_LR
    batch_size = batch_size or BATCH_SIZE
    num_layers = num_layers or BERT_NUM_LAYERS

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    participants = load_dataset() if data_path is None else load_dataset(data_path)

    # Split into train/val
    n = len(participants)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    torch.manual_seed(SEED)
    indices = torch.randperm(n).tolist()
    train_data = [participants[i] for i in indices[:n_train]]
    val_data = [participants[i] for i in indices[n_train:n_train + n_val]]

    train_dataset = GeneSequenceDataset(train_data)
    val_dataset = GeneSequenceDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

    # Model
    model = SNPBERTForMLM(num_layers=num_layers).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=MLM_WEIGHT_DECAY)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Training loop
    best_val_loss = float("inf")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt_name = checkpoint_name or "snpbert_pretrained.pt"
    checkpoint_path = os.path.join(CHECKPOINT_DIR, ckpt_name)

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_steps = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]",
                          leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Apply dynamic masking
            masked_ids, labels = apply_mlm_masking(input_ids, attention_mask)

            loss, _ = model(masked_ids, attention_mask, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_steps += 1

        avg_train_loss = train_loss / max(train_steps, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]",
                              leave=False):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                masked_ids, labels = apply_mlm_masking(input_ids, attention_mask)
                loss, _ = model(masked_ids, attention_mask, labels)
                val_loss += loss.item()
                val_steps += 1

        avg_val_loss = val_loss / max(val_steps, 1)

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "num_layers": num_layers,
            }, checkpoint_path)
            print(f"  -> Saved best model (val_loss={best_val_loss:.4f})")

    print(f"\nPre-training complete. Best val_loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    return checkpoint_path


if __name__ == "__main__":
    train_mlm()
