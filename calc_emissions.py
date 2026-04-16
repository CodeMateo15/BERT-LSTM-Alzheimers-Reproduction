"""
Recalculate carbon emissions from results/emissions.csv with GPU energy correction.

CodeCarbon reports 0 GPU energy because the laptop GPU doesn't expose power readings
via NVML. This script estimates GPU energy from nvidia-smi Power Samples average
(~52W) and the recorded duration.

Usage:
    python calc_emissions.py
    python calc_emissions.py --gpu-watts 52    # override GPU power estimate
"""

import argparse
import pandas as pd
import os

def main():
    parser = argparse.ArgumentParser(description="Recalculate emissions with GPU correction")
    parser.add_argument("--csv", default="results/emissions.csv", help="Path to emissions CSV")
    parser.add_argument("--gpu-watts", type=float, default=52.0,
                        help="Average GPU power in watts (from nvidia-smi, default: 52)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Use the most recent run (last row)
    row = df.iloc[-1]

    duration_s = row["duration"]
    cpu_kwh = row["cpu_energy"]
    ram_kwh = row["ram_energy"]
    gpu_kwh_reported = row["gpu_energy"]
    emissions_reported = row["emissions"]
    carbon_intensity = emissions_reported / max(cpu_kwh + ram_kwh, 1e-12)  # kg CO2 / kWh

    # Estimate GPU energy
    if gpu_kwh_reported < 1e-9:
        gpu_kwh = args.gpu_watts * duration_s / 3600 / 1000
        gpu_note = f"(estimated from {args.gpu_watts:.0f}W avg)"
    else:
        gpu_kwh = gpu_kwh_reported
        gpu_note = "(measured)"

    total_kwh = cpu_kwh + ram_kwh + gpu_kwh
    total_emissions = carbon_intensity * total_kwh

    # Constants
    ENERGY_COST = 0.269141194  # USD per kWh (US avg)
    CAR_KG_PER_KM = 0.12
    TV_DAILY_WH = 138
    US_WEEKLY_KG = (13.3 * 1000) / 52

    print(f"{'='*60}")
    print(f"Carbon Emissions Summary (GPU-corrected)")
    print(f"{'='*60}")
    print(f"\n  Run:                   {row['timestamp']}")
    print(f"  GPU:                   {row['gpu_model']}")
    print(f"  CPU:                   {row['cpu_model']}")
    print(f"  Region:                {row['region']}, {row['country_iso_code']}")
    print(f"  Carbon intensity:      {carbon_intensity:.4f} kg CO2/kWh")
    print(f"\n  Duration:              {duration_s:.2f} s ({duration_s/60:.1f} min)")
    print(f"\n  Energy breakdown:")
    print(f"    CPU energy:          {cpu_kwh:.7f} kWh")
    print(f"    RAM energy:          {ram_kwh:.7f} kWh")
    print(f"    GPU energy:          {gpu_kwh:.7f} kWh {gpu_note}")
    print(f"    --------------------------------")
    print(f"    Total energy:        {total_kwh:.7f} kWh")
    print(f"    Total cost:          ${total_kwh * ENERGY_COST:.4f} USD")
    print(f"\n  Emissions:")
    print(f"    CodeCarbon (no GPU): {emissions_reported:.7f} kg CO2eq")
    print(f"    Corrected (w/ GPU):  {total_emissions:.7f} kg CO2eq")
    print(f"\n  Equivalencies:")
    print(f"    Car distance:        {total_emissions / CAR_KG_PER_KM:.4f} km driven")
    print(f"    TV usage:            {(total_kwh / (TV_DAILY_WH / 1000)):.4f} days of TV")
    print(f"    US citizen:          {(total_emissions / US_WEEKLY_KG) * 100:.6f}% of weekly per-capita emissions")
    print(f"    Phone charges:       {total_kwh * 1000 / 12:.1f} full phone charges (~12 Wh each)")
    print(f"\n{'='*60}")

    # Also show all runs if multiple
    if len(df) > 1:
        print(f"\nAll runs in {args.csv}:")
        for i, r in df.iterrows():
            d = r["duration"]
            gpu_est = args.gpu_watts * d / 3600 / 1000 if r["gpu_energy"] < 1e-9 else r["gpu_energy"]
            total = r["cpu_energy"] + r["ram_energy"] + gpu_est
            ci = r["emissions"] / max(r["cpu_energy"] + r["ram_energy"], 1e-12)
            em = ci * total
            print(f"  [{i}] {r['timestamp']}  {d/60:.1f} min  {total:.4f} kWh  {em:.6f} kg CO2eq")


if __name__ == "__main__":
    main()
