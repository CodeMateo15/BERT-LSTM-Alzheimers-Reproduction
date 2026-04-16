"""
Synthetic SNP data generator that mimics ADNI dataset structure.

Generates diploid genotype sequences for 623 participants across 10 AD-associated
genes. Injects a learnable signal into AD participants by shifting allele
frequencies on key genes (APOE, BIN1, ABCA7).
"""

import json
import os
import numpy as np
from config import (
    NUM_AD, NUM_NC, GENE_SNP_COUNTS, GENE_NAMES,
    NUM_DIPLOID_CHARS, SEED, DATA_DIR
)

# Diploid genotype encoding (Table 1 from paper)
# Each diploid pair maps to a single character A-J
DIPLOID_MAP = {
    "AA": "A", "AC": "B", "AG": "C", "AT": "D",
    "CC": "E", "CG": "F", "CT": "G",
    "GG": "H", "GT": "I",
    "TT": "J",
}
DIPLOID_CHARS = list("ABCDEFGHIJ")  # index 0-9


def _make_gene_profile(num_snps, rng):
    """Create a base allele frequency distribution for a gene.

    Returns an array of shape (num_snps, 10) where each row sums to 1,
    representing the probability of each diploid character at that SNP site.
    """
    # Dirichlet produces realistic-looking frequency distributions
    alpha = rng.uniform(0.1, 2.0, size=(num_snps, NUM_DIPLOID_CHARS))
    probs = rng.dirichlet(np.ones(NUM_DIPLOID_CHARS) * 0.5, size=num_snps)
    return probs


def _shift_frequencies(base_probs, shift_strength, rng):
    """Shift allele frequencies to create a disease-associated signal.

    Randomly boosts some alleles and suppresses others at each SNP site.
    """
    noise = rng.uniform(-shift_strength, shift_strength, size=base_probs.shape)
    shifted = base_probs + noise
    shifted = np.clip(shifted, 0.01, None)
    # Re-normalize rows to sum to 1
    shifted = shifted / shifted.sum(axis=1, keepdims=True)
    return shifted


def _sample_sequence(probs, rng):
    """Sample a diploid sequence from a probability distribution."""
    num_snps = probs.shape[0]
    chars = []
    for i in range(num_snps):
        idx = rng.choice(NUM_DIPLOID_CHARS, p=probs[i])
        chars.append(DIPLOID_CHARS[idx])
    return "".join(chars)


def generate_dataset(seed=SEED):
    """Generate the full synthetic dataset.

    Returns:
        list of dicts, each with keys: 'id', 'label' (0=NC, 1=AD),
        and one key per gene name containing the diploid-encoded string.
    """
    rng = np.random.default_rng(seed)

    # Genes with stronger AD-associated signal
    ad_signal_genes = {"APOE": 0.20, "BIN1": 0.12, "ABCA7": 0.10}
    # Remaining genes get a weaker signal
    weak_signal = 0.03

    # Create base frequency profiles for each gene
    gene_profiles_nc = {}
    gene_profiles_ad = {}
    for gene, num_snps in GENE_SNP_COUNTS.items():
        base = _make_gene_profile(num_snps, rng)
        gene_profiles_nc[gene] = base
        shift = ad_signal_genes.get(gene, weak_signal)
        gene_profiles_ad[gene] = _shift_frequencies(base, shift, rng)

    # Generate participant data
    participants = []

    # AD participants
    for i in range(NUM_AD):
        record = {"id": f"AD_{i:04d}", "label": 1}
        for gene in GENE_NAMES:
            record[gene] = _sample_sequence(gene_profiles_ad[gene], rng)
        participants.append(record)

    # NC participants
    for i in range(NUM_NC):
        record = {"id": f"NC_{i:04d}", "label": 0}
        for gene in GENE_NAMES:
            record[gene] = _sample_sequence(gene_profiles_nc[gene], rng)
        participants.append(record)

    # Shuffle
    rng.shuffle(participants)
    return participants


def save_dataset(participants, filename="synthetic_adni.json"):
    """Save dataset to JSON."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w") as f:
        json.dump(participants, f, indent=2)
    print(f"Saved {len(participants)} participants to {path}")
    return path


def load_dataset(filename="synthetic_adni.json"):
    """Load dataset from JSON."""
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    data = generate_dataset()
    save_dataset(data)

    # Quick verification
    print(f"Total participants: {len(data)}")
    print(f"AD: {sum(1 for p in data if p['label'] == 1)}")
    print(f"NC: {sum(1 for p in data if p['label'] == 0)}")
    print(f"\nSample participant keys: {list(data[0].keys())}")
    for gene in GENE_NAMES:
        print(f"  {gene}: length={len(data[0][gene])}, sample='{data[0][gene][:20]}...'")
