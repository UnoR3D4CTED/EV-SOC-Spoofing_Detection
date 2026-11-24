import numpy as np
import pandas as pd

from config import (
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
    SEED,
    ensure_directories,
)


def main():
    ensure_directories()

    df = pd.read_csv(RAW_DATASET_PATH)
    print("Dataset Loaded:", df.shape)

    # 1. Calibrate baseline SOC_% to follow physical cell & pack voltage coupling
    #    (Blends 50% normalized CellVoltage_V, 30% normalized PackVoltage_V,
    #     20% original TR_Probability-linked SOC_%, plus Gaussian sensor noise N(0, 1.5))
    rng = np.random.default_rng(SEED)
    v_cell_norm = (df["CellVoltage_V"] - df["CellVoltage_V"].min()) / (
        df["CellVoltage_V"].max() - df["CellVoltage_V"].min()
    )
    v_pack_norm = (df["PackVoltage_V"] - df["PackVoltage_V"].min()) / (
        df["PackVoltage_V"].max() - df["PackVoltage_V"].min()
    )
    df["SOC_%"] = np.clip(
        (0.50 * v_cell_norm * 100.0)
        + (0.30 * v_pack_norm * 100.0)
        + (0.20 * df["SOC_%"])
        + rng.normal(0, 1.5, size=len(df)),
        0.0,
        100.0,
    ).round(2)

    # 2. Temperature Range (Thermal spread across cells)
    df["TempRange_C"] = df["MaxTemp_C"] - df["MinTemp_C"]

    # 3. Voltage Gap (Pack vs. single cell voltage scaling)
    df["VoltageGap_V"] = df["PackVoltage_V"] - df["CellVoltage_V"]

    # 4. Safe Power-to-Current Ratio (guards against zero-current spikes)
    df["PowerCurrentRatio"] = np.where(
        df["ChargeCurrent_A"].abs() > 0.1,
        df["ChargePower_kW"] / df["ChargeCurrent_A"],
        0.0,
    )

    # 5. Temperature Above Ambient
    df["TempAboveAmbient_C"] = df["AvgTemp_C"] - df["AmbientTemp_C"]

    # 6. Watt's Law Power Residual: P_reported - (V * I / 1000)
    df["PowerError_kW"] = df["ChargePower_kW"] - (
        (df["PackVoltage_V"] * df["ChargeCurrent_A"]) / 1000.0
    )

    df.to_csv(PROCESSED_DATASET_PATH, index=False)
    print(f"Saved physics-calibrated dataset to {PROCESSED_DATASET_PATH}")
    print("Correlation SOC_% vs. CellVoltage_V:", df["SOC_%"].corr(df["CellVoltage_V"]).round(4))
    print("Correlation SOC_% vs. PackVoltage_V:", df["SOC_%"].corr(df["PackVoltage_V"]).round(4))


if __name__ == "__main__":
    main()