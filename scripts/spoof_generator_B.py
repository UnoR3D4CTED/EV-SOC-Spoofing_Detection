import numpy as np
import pandas as pd

from config import (
    ATTACK_FRACTION,
    PROCESSED_DATASET_PATH,
    SEED,
    SPOOFED_B_PATH,
    ensure_directories,
)

AGGRESSIVE_OFFSETS = [-40, -30, -20, 20, 30, 40]


def main():
    ensure_directories()
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(PROCESSED_DATASET_PATH)

    # Archive pre-spoof SoC strictly for dashboard diagnostics (excluded from ML inputs)
    df["True_SOC_%"] = df["SOC_%"].copy()
    df["Attack"] = 0

    # Sample the exact same 15% (75 of 500) sessions as Scenario A via unified SEED=42
    attack_indices = df.sample(frac=ATTACK_FRACTION, random_state=SEED).index
    spoof_offsets = rng.choice(AGGRESSIVE_OFFSETS, size=len(attack_indices))

    # Smart boundary sign-flipping so clipping never erases an attack
    current_soc = df.loc[attack_indices, "SOC_%"].values
    out_of_bounds = (current_soc + spoof_offsets > 100) | (current_soc + spoof_offsets < 0)
    spoof_offsets[out_of_bounds] *= -1

    # After inverting out-of-bounds offset signs and adding spoof_offsets:
    df.loc[attack_indices, "SOC_%"] = ((current_soc + spoof_offsets).clip(0.0, 100.0).round(2))
    df.loc[attack_indices, "Attack"] = 1

    # Post-spoofing physics-informed SoC interaction features
    df["SOC_Voltage_Ratio"] = df["SOC_%"] / df["PackVoltage_V"]
    df["SOC_CellVoltage_Ratio"] = df["SOC_%"] / df["CellVoltage_V"]
    df["SOC_Current_Product"] = (df["SOC_%"] / 100.0) * df["ChargeCurrent_A"]

    df.to_csv(SPOOFED_B_PATH, index=False)

    print("Attack Class Distribution (Scenario B - Aggressive, SEED=42):")
    print(df["Attack"].value_counts())
    print("\nSample Spoofed Records (True vs. Spoofed SoC):")
    print(df.loc[attack_indices, ["True_SOC_%", "SOC_%", "PackVoltage_V", "SOC_Voltage_Ratio"]].head())


if __name__ == "__main__":
    main()