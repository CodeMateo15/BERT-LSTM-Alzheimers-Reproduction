"""
Main entry point for the SNPBERT-LSTM re-implementation.

Usage:
    python main.py --step all          # Run everything end-to-end
    python main.py --step generate     # Only generate synthetic data
    python main.py --step pretrain     # Only run MLM pre-training
    python main.py --step classify     # Only run classification
    python main.py --step evaluate     # Only run evaluation/visualization
    python main.py --fast              # Use reduced model for quick testing
    python main.py --step all --fast   # Full pipeline in fast mode
"""

import argparse
import os
import sys
from matplotlib.pylab import rint
import torch
from codecarbon import EmissionsTracker

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from config import CHECKPOINT_DIR, RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(
        description="SNPBERT-LSTM: Genomic Data Representation (Re-implementation)"
    )
    parser.add_argument(
        "--step",
        choices=["all", "generate", "pretrain", "classify", "gene", "ad", "evaluate"],
        default="all",
        help="Which step to run (default: all)"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced model/epochs for quick testing"
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use real ADNI data (data/real_adni.json) instead of synthetic"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device: 'cuda' or 'cpu' (auto-detected if not set)"
    )
    args = parser.parse_args()

    if args.fast:
        config.apply_fast_mode()
        print(">>> FAST MODE: reduced layers/epochs for quick testing")

    # Determine data source
    if args.real:
        data_filename = "real_adni.json"
        ckpt_name = "snpbert_pretrained_real.pt"
        print(">>> REAL DATA MODE: using data/real_adni.json")
        from data_generator import load_dataset
        dataset = load_dataset(data_filename)
        config.update_from_dataset(dataset)
        print(f"    Participants: {config.NUM_PARTICIPANTS} (AD={config.NUM_AD}, NC={config.NUM_NC})")
        print(f"    MAX_SEQ_LEN: {config.MAX_SEQ_LEN}")
        print(f"    Gene SNP counts: {config.GENE_SNP_COUNTS}")
    else:
        data_filename = "synthetic_adni.json"
        ckpt_name = "snpbert_pretrained.pt"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"BERT layers: {config.BERT_NUM_LAYERS}")
    print(f"MLM epochs: {config.MLM_EPOCHS}")
    print(f"Classify epochs: {config.CLASSIFY_EPOCHS}")
    print()

    num_layers = config.BERT_NUM_LAYERS
    ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)

    # ── Carbon emissions tracking ─────────────────────────────────────
    tracker = EmissionsTracker(
        project_name="snpbert-lstm",
        output_dir=RESULTS_DIR,
        output_file="emissions.csv",
        log_level="error",
        allow_multiple_runs=True,
    )
    tracker.start()

    # ── Step 1: Generate synthetic data ────────────────────────────────
    if args.step in ("all", "generate") and not args.real:
        print("=" * 60)
        print("STEP 1: Generating Synthetic Data")
        print("=" * 60)
        from data_generator import generate_dataset, save_dataset
        data = generate_dataset()
        save_dataset(data)
        print()
    elif args.step in ("all", "generate") and args.real:
        print("=" * 60)
        print("STEP 1: Skipped (using real data)")
        print("=" * 60)
        print()

    # ── Step 2: MLM Pre-training ───────────────────────────────────────
    if args.step in ("all", "pretrain"):
        print("=" * 60)
        print("STEP 2: MLM Pre-training")
        print("=" * 60)
        from train_pretrain import train_mlm
        train_mlm(
            data_path=data_filename,
            epochs=config.MLM_EPOCHS,
            batch_size=config.BATCH_SIZE,
            num_layers=num_layers,
            device=device,
            checkpoint_name=ckpt_name,
        )
        print()

    # ── Step 3: Gene Classification ────────────────────────────────────
    if args.step in ("all", "classify", "gene"):
        print("=" * 60)
        print("STEP 3: Gene Classification (10-class, 5-fold CV)")
        print("=" * 60)
        from train_classify import train_gene_classification
        train_gene_classification(
            pretrained_path=ckpt_path,
            epochs=config.CLASSIFY_EPOCHS,
            batch_size=config.BATCH_SIZE,
            num_layers=num_layers,
            device=device,
            freeze_bert=True,
            data_filename=data_filename,
        )
        print()

    # ── Step 4: AD/NC Classification ───────────────────────────────────
    if args.step in ("all", "classify", "ad"):
        print("=" * 60)
        print("STEP 4: AD/NC Classification (binary, 5-fold CV)")
        print("=" * 60)
        from train_classify import train_ad_classification
        train_ad_classification(
            pretrained_path=ckpt_path,
            epochs=config.CLASSIFY_EPOCHS,
            batch_size=min(config.BATCH_SIZE, 8),
            num_layers=num_layers,
            device=device,
            freeze_bert=True,
            data_filename=data_filename,
        )
        print()

    # ── Step 5: Evaluation & Visualization ─────────────────────────────
    if args.step in ("all", "evaluate"):
        print("=" * 60)
        print("STEP 5: Evaluation & Visualization")
        print("=" * 60)
        from evaluate import run_evaluation
        run_evaluation(num_layers=num_layers, device=device,
                       data_filename=data_filename,
                       checkpoint_name=ckpt_name)
        print()

    # ── Stop carbon tracking ─────────────────────────────────────────
    emissions = tracker.stop()

    # Constants for equivalencies
    CAR_EMISSION_FACTOR = 0.12        # kgCO2 per km
    TV_DAILY_WH = 138                 # Wh per day
    US_WEEKLY_KG = (13.3 * 1000) / 52  # kg CO2 per week for avg US citizen
    GPU_AVG_WATTS = 52.0              # measured via nvidia-smi Power Samples
    ENERGY_COST_PER_KWH = 0.269141194  # USD

    data = tracker.final_emissions_data
    duration_s = data.duration
    cpu_kwh = data.cpu_energy
    ram_kwh = data.ram_energy
    gpu_kwh_reported = data.gpu_energy

    # If CodeCarbon failed to read GPU power (reports 0), estimate from
    # nvidia-smi Power Samples average (~52W) and run duration
    if gpu_kwh_reported < 1e-9:
        gpu_kwh = GPU_AVG_WATTS * duration_s / 3600 / 1000  # W * s → kWh
        gpu_note = f" (estimated from nvidia-smi avg {GPU_AVG_WATTS:.0f}W)"
    else:
        gpu_kwh = gpu_kwh_reported
        gpu_note = ""

    total_kwh = cpu_kwh + ram_kwh + gpu_kwh

    # Recompute emissions with GPU included
    # Use CodeCarbon's carbon intensity (kg CO2 per kWh) from the region
    if emissions is not None and (cpu_kwh + ram_kwh) > 0:
        carbon_intensity = emissions / (cpu_kwh + ram_kwh)  # kg CO2 / kWh
        total_emissions = carbon_intensity * total_kwh
    else:
        total_emissions = emissions or 0.0

    if emissions is not None:
        print(f"\n{'='*60}")
        print("\nCarbon Emissions Summary:")
        print(f"  Total CO2 emitted:     {total_emissions:.7f} kg CO2eq")
        print(f"  Total energy consumed: {total_kwh:.7f} kWh")
        print(f"  Total cost of energy:  ${total_kwh * ENERGY_COST_PER_KWH:.7f} USD")
        print(f"    CPU energy:          {cpu_kwh:.7f} kWh")
        print(f"    RAM energy:          {ram_kwh:.7f} kWh")
        print(f"    GPU energy:          {gpu_kwh:.7f} kWh{gpu_note}")
        print(f"  Duration:              {duration_s:.2f} s ({duration_s/60:.1f} min)")

        print("\nEquivalency Estimates:")
        print(f"  Car distance:          {total_emissions / CAR_EMISSION_FACTOR:.4f} km driven")
        print(f"  TV usage:              {(total_kwh / (TV_DAILY_WH / 1000)):.4f} days of TV")
        print(f"  US citizen:            {(total_emissions / US_WEEKLY_KG) * 100:.6f}% of weekly per-capita emissions")

        print(f"\nDetailed log: {os.path.join(RESULTS_DIR, 'emissions.csv')}")
        print(f"{'='*60}")

    print("Done!")


if __name__ == "__main__":
    main()
