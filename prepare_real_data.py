"""
Preprocess real ADNI PLINK genotype data into the JSON format expected by the
SNPBERT-LSTM pipeline.

Reads ADNI1 GWAS PLINK binary files (.bed/.bim/.fam) and the diagnostic summary
CSV, extracts SNPs within the 10 target AD-associated gene regions, converts
genotypes to diploid-encoded strings (A-J), and saves the result as JSON.

Usage:
    python prepare_real_data.py
    python prepare_real_data.py --padding 50000
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from bed_reader import open_bed

from config import DATA_DIR, GENE_NAMES

# ── Gene coordinates (GRCh37 / hg19) ─────────────────────────────────────────
# RefSeq canonical coordinates for the 10 AD-associated genes.
# Padding is added at runtime (default ±50 kb).
GENE_COORDS = {
    #            (chrom, start,      end)
    "ABCA7":    (19,  1_040_101,   1_065_571),
    "APOE":     (19, 45_409_039,  45_412_650),
    "BIN1":     ( 2, 127_805_603, 127_864_931),
    "CLU":      ( 8,  27_454_434,  27_512_230),
    "CR1":      ( 1, 207_669_472, 207_815_110),
    "PICALM":   (11,  85_668_086,  85_775_957),
    "MS4A6A":   (11,  59_930_565,  59_949_607),
    "CD33":     (19,  51_728_333,  51_741_579),
    "MS4A4E":   (11,  60_008_218,  60_020_936),
    "CD2AP":    ( 6,  71_214_542,  71_477_600),
}

# Diploid genotype encoding (Table 1 from paper)
DIPLOID_MAP = {
    ("A", "A"): "A", ("A", "C"): "B", ("A", "G"): "C", ("A", "T"): "D",
    ("C", "C"): "E", ("C", "G"): "F", ("C", "T"): "G",
    ("G", "G"): "H", ("G", "T"): "I",
    ("T", "T"): "J",
}

# ── Default PLINK file paths ──────────────────────────────────────────────────
PLINK_PRESETS = {
    "adni1": os.path.join(DATA_DIR, "ADNI_1_GWAS_Plink",
                          "ADNI_cluster_01_forward_757LONI"),
    "omni": os.path.join(DATA_DIR, "WGS_Omni2.5M_20140220",
                         "WGS_Omni25_BIN_wo_ConsentsIssues"),
}
DEFAULT_PLINK = "omni"
DIAG_PATH = os.path.join(DATA_DIR, "Diagnostic Summary [ADNI1,GO,2,3,4] .csv")
DEMO_PATH = os.path.join(DATA_DIR, "Subject Demographics.csv")


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_bim(path):
    """Parse a PLINK .bim file.

    Returns a DataFrame with columns: chr, rsid, cm, pos, a1, a2
    Filters out SNPs with missing alleles (coded as '0').
    """
    cols = ["chr", "rsid", "cm", "pos", "a1", "a2"]
    bim = pd.read_csv(path, sep="\t", header=None, names=cols,
                       dtype={"chr": int, "pos": int, "a1": str, "a2": str})
    # Remove SNPs with missing alleles
    n_before = len(bim)
    bim = bim[(bim["a1"] != "0") & (bim["a2"] != "0")].copy()
    n_removed = n_before - len(bim)
    if n_removed:
        print(f"  Filtered {n_removed} SNPs with missing alleles")
    # Remove SNPs with no position (chr=0)
    n_before2 = len(bim)
    bim = bim[bim["chr"] != 0].copy()
    n_nopos = n_before2 - len(bim)
    if n_nopos:
        print(f"  Filtered {n_nopos} SNPs with no chromosomal position")
    return bim


def load_fam(path):
    """Parse a PLINK .fam file. Returns list of PTIDs (Individual IDs)."""
    cols = ["fid", "iid", "pid", "mid", "sex", "pheno"]
    fam = pd.read_csv(path, sep=r"\s+", header=None, names=cols, dtype=str)
    return fam["iid"].tolist()


def load_diagnoses(csv_path=DIAG_PATH, include_mci=False):
    """Load diagnoses from the ADNI diagnostic summary CSV.

    Args:
        csv_path: Path to the diagnostic summary CSV.
        include_mci: If True, include MCI subjects grouped with AD.

    Uses the earliest available diagnosis across all visits/phases.
    Returns dict of PTID -> label (0=NC, 1=AD).
    """
    df = pd.read_csv(csv_path)

    if include_mci:
        # Include CN (1), MCI (2), and AD (3)
        df = df[df["DIAGNOSIS"].isin([1, 2, 3])]
    else:
        # Only CN (1) and AD (3), exclude MCI (2)
        df = df[df["DIAGNOSIS"].isin([1, 3])]

    # Use earliest diagnosis per subject (across all visits/phases)
    df = df.sort_values("EXAMDATE").drop_duplicates(subset="PTID", keep="first")

    # Map: 1 -> 0 (NC), 2 -> 1 (MCI grouped with AD), 3 -> 1 (AD)
    label_map = {1: 0, 2: 1, 3: 1}
    diagnoses = {}
    for _, row in df.iterrows():
        ptid = row["PTID"]
        diagnoses[ptid] = label_map[row["DIAGNOSIS"]]

    return diagnoses


def load_european_ptids(csv_path=DEMO_PATH):
    """Load PTIDs of European-ancestry (White, non-Hispanic) subjects.

    Uses PTRACCAT=5 (White) from Subject Demographics.
    This is a simpler proxy for the paper's MDS-based ancestry filtering.
    """
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset="PTID")
    # PTRACCAT codes: 1=Am Indian, 2=Asian, 3=Hawaiian, 4=Black, 5=White
    european = df[df["PTRACCAT"].astype(str).str.strip() == "5"]
    return set(european["PTID"].tolist())


def get_gene_snp_indices(bim, padding=50_000):
    """Find BIM row indices for SNPs within each gene region (+ padding).

    Returns dict of gene_name -> list of original BIM row indices, sorted by
    genomic position.
    """
    gene_snps = {}
    for gene in GENE_NAMES:
        chrom, start, end = GENE_COORDS[gene]
        padded_start = max(0, start - padding)
        padded_end = end + padding

        mask = (bim["chr"] == chrom) & (bim["pos"] >= padded_start) & (bim["pos"] <= padded_end)
        matched = bim[mask].sort_values("pos")
        gene_snps[gene] = matched.index.tolist()

    return gene_snps


def encode_genotypes(geno_col, a1, a2):
    """Encode a single SNP column (0/1/2/NaN) to diploid characters.

    Args:
        geno_col: numpy array of shape (n_subjects,) with values 0, 1, 2, or NaN.
        a1: Allele 1 string (e.g., 'A', 'C', 'G', 'T').
        a2: Allele 2 string.

    Returns:
        List of single characters (A-J) for each subject.
    """
    # Mode imputation for NaN values
    valid = geno_col[~np.isnan(geno_col)]
    if len(valid) > 0:
        mode_val = float(np.round(np.median(valid)))  # use median as robust mode
        # Actually compute true mode
        vals, counts = np.unique(valid.astype(int), return_counts=True)
        mode_val = float(vals[np.argmax(counts)])
    else:
        mode_val = 0.0

    results = []
    for g in geno_col:
        if np.isnan(g):
            g = mode_val
        g = int(round(g))

        # Map PLINK encoding to allele pair
        if g == 0:
            pair = tuple(sorted([a1, a1]))
        elif g == 1:
            pair = tuple(sorted([a1, a2]))
        else:  # g == 2
            pair = tuple(sorted([a2, a2]))

        char = DIPLOID_MAP.get(pair)
        if char is None:
            # Fallback for unexpected allele combinations (e.g., indels)
            char = "E"  # default to most common homozygous
        results.append(char)

    return results


def build_dataset(plink_prefix, padding=50_000, filter_european=False,
                   include_mci=False):
    """Build the real ADNI dataset JSON from PLINK files and diagnostic CSV.

    Args:
        plink_prefix: Path prefix for PLINK files (without .bed/.bim/.fam).
        padding: Gene region padding in bp.
        filter_european: If True, keep only European-ancestry subjects.
        include_mci: If True, include MCI subjects (grouped with AD).

    Returns list of participant dicts in the same format as synthetic_adni.json.
    """
    bed_path = plink_prefix + ".bed"
    bim_path = plink_prefix + ".bim"
    fam_path = plink_prefix + ".fam"

    print("Loading BIM file...")
    bim = load_bim(bim_path)
    print(f"  {len(bim)} SNPs after filtering")

    print("Loading FAM file...")
    ptids = load_fam(fam_path)
    print(f"  {len(ptids)} subjects in PLINK data")

    print("Loading diagnoses...")
    diagnoses = load_diagnoses(include_mci=include_mci)
    print(f"  {len(diagnoses)} subjects with baseline CN/AD diagnosis")
    n_nc = sum(1 for v in diagnoses.values() if v == 0)
    n_ad = sum(1 for v in diagnoses.values() if v == 1)
    print(f"  NC: {n_nc}, AD: {n_ad}")

    # Optionally filter to European-ancestry subjects
    if filter_european:
        print("\nFiltering to European-ancestry subjects...")
        european_ptids = load_european_ptids()
        diagnoses = {k: v for k, v in diagnoses.items() if k in european_ptids}
        n_nc = sum(1 for v in diagnoses.values() if v == 0)
        n_ad = sum(1 for v in diagnoses.values() if v == 1)
        print(f"  After ancestry filter: {len(diagnoses)} subjects (NC: {n_nc}, AD: {n_ad})")

    # Intersect PLINK subjects with diagnosed subjects
    ptid_to_idx = {ptid: i for i, ptid in enumerate(ptids)}
    matched_ptids = [ptid for ptid in ptids if ptid in diagnoses]
    matched_indices = [ptid_to_idx[ptid] for ptid in matched_ptids]
    print(f"\n  Matched subjects (in PLINK & have CN/AD diagnosis): {len(matched_ptids)}")

    if not matched_ptids:
        print("ERROR: No subjects matched between PLINK and diagnostic data!")
        return []

    # Find SNPs for each gene
    print(f"\nFinding gene SNPs (padding=±{padding/1000:.0f}kb)...")
    gene_snps = get_gene_snp_indices(bim, padding=padding)
    for gene in GENE_NAMES:
        n = len(gene_snps[gene])
        print(f"  {gene}: {n} SNPs")

    # Check for genes with 0 SNPs
    empty_genes = [g for g in GENE_NAMES if len(gene_snps[g]) == 0]
    if empty_genes:
        print(f"\nWARNING: No SNPs found for genes: {empty_genes}")
        print("These genes will have empty sequences. Consider increasing padding.")

    # Read genotypes and encode
    print("\nReading genotypes from BED file...")
    with open_bed(bed_path) as bed:
        # Collect all SNP indices we need
        all_snp_indices = []
        gene_slice_map = {}  # gene -> (start, end) in the collected array
        offset = 0
        for gene in GENE_NAMES:
            indices = gene_snps[gene]
            gene_slice_map[gene] = (offset, offset + len(indices))
            all_snp_indices.extend(indices)
            offset += len(indices)

        if all_snp_indices:
            # Read all needed SNPs at once for efficiency
            # bed_reader uses tuple indexing: (row_indices, col_indices)
            geno = bed.read(index=(np.array(matched_indices),
                                   np.array(all_snp_indices)),
                            dtype="float32")
            print(f"  Genotype matrix shape: {geno.shape}")
        else:
            print("ERROR: No SNPs found in any gene region!")
            return []

    # Filter SNPs with >5% missingness
    print("\nFiltering high-missingness SNPs...")
    miss_rate = np.isnan(geno).mean(axis=0)
    high_miss = miss_rate > 0.05
    if high_miss.any():
        print(f"  Removing {high_miss.sum()} SNPs with >5% missingness")
        # Need to update gene_slice_map and geno
        keep_mask = ~high_miss
        # Rebuild gene slices accounting for removed SNPs
        new_gene_slices = {}
        new_offset = 0
        for gene in GENE_NAMES:
            start, end = gene_slice_map[gene]
            gene_keep = keep_mask[start:end]
            n_kept = gene_keep.sum()
            new_gene_slices[gene] = (new_offset, new_offset + n_kept)
            new_offset += n_kept
        gene_slice_map = new_gene_slices
        geno = geno[:, keep_mask]
        print(f"  Genotype matrix after filtering: {geno.shape}")

        # Update SNP indices for allele lookup
        kept_snp_indices = np.array(all_snp_indices)[keep_mask]
    else:
        kept_snp_indices = np.array(all_snp_indices)

    # Encode genotypes to diploid characters (vectorized per-SNP)
    print("\nEncoding genotypes to diploid characters...")

    # Pre-encode all SNPs at once: result is (n_subjects, n_snps) array of chars
    n_subj, n_snps_total = geno.shape
    encoded_matrix = np.empty((n_subj, n_snps_total), dtype="U1")

    for col_j in range(n_snps_total):
        orig_idx = kept_snp_indices[col_j]
        a1 = bim.loc[orig_idx, "a1"]
        a2 = bim.loc[orig_idx, "a2"]
        encoded_matrix[:, col_j] = encode_genotypes(geno[:, col_j], a1, a2)

    # Assemble participant records
    participants = []
    for subj_i, ptid in enumerate(matched_ptids):
        record = {
            "id": ptid,
            "label": diagnoses[ptid],
        }
        for gene in GENE_NAMES:
            start, end = gene_slice_map[gene]
            if start == end:
                record[gene] = ""
            else:
                record[gene] = "".join(encoded_matrix[subj_i, start:end])
        participants.append(record)

    # Shuffle with fixed seed
    rng = np.random.default_rng(42)
    rng.shuffle(participants)

    return participants


def main():
    parser = argparse.ArgumentParser(
        description="Convert ADNI PLINK data to JSON for SNPBERT-LSTM pipeline"
    )
    parser.add_argument("--plink", default=DEFAULT_PLINK,
                        help="PLINK preset name (adni1, omni) or path prefix "
                             f"(default: {DEFAULT_PLINK})")
    parser.add_argument("--padding", type=int, default=50_000,
                        help="Gene region padding in bp (default: 50000)")
    parser.add_argument("--european", action="store_true",
                        help="Filter to European-ancestry subjects only")
    parser.add_argument("--include-mci", action="store_true",
                        help="Include MCI subjects (grouped with AD)")
    parser.add_argument("--output", default="real_adni.json",
                        help="Output filename (saved in data/ dir)")
    args = parser.parse_args()

    # Resolve PLINK prefix
    plink_prefix = PLINK_PRESETS.get(args.plink, args.plink)
    print(f"PLINK prefix: {plink_prefix}")

    participants = build_dataset(plink_prefix, padding=args.padding,
                                 filter_european=args.european,
                                 include_mci=args.include_mci)

    if not participants:
        print("No data generated. Check your input files.")
        return

    # Save
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, args.output)
    with open(out_path, "w") as f:
        json.dump(participants, f, indent=2)

    # Summary
    n_ad = sum(1 for p in participants if p["label"] == 1)
    n_nc = sum(1 for p in participants if p["label"] == 0)
    print(f"\n{'='*60}")
    print(f"Dataset saved to: {out_path}")
    print(f"Total participants: {len(participants)}")
    print(f"  AD: {n_ad}, NC: {n_nc}")
    print(f"\nPer-gene SNP counts:")
    for gene in GENE_NAMES:
        n = len(participants[0][gene])
        print(f"  {gene}: {n}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
