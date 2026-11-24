import matplotlib
matplotlib.use("Agg")  # Non-blocking backend so macOS never stalls on GUI windows

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import (
    FIGURES_DIR,
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
    SPOOFED_A_PATH,
    SPOOFED_B_PATH,
    ensure_directories,
)


def main():
    ensure_directories()

    df_raw = pd.read_csv(RAW_DATASET_PATH)
    df = pd.read_csv(PROCESSED_DATASET_PATH) if PROCESSED_DATASET_PATH.exists() else df_raw

    print("\nDataset Shape:", df.shape)
    print("\nColumn Names:", df.columns.tolist())
    print("\nMissing Values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nSummary Statistics:")
    print(df.describe().T[["mean", "std", "min", "50%", "max"]])

    sns.set_theme(style="whitegrid")

    # 1. State of Charge Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["SOC_%"], bins=30, kde=True, color="#2b5c8f")
    plt.title("State of Charge (SoC) Distribution")
    plt.xlabel("State of Charge (%)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "soc_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Pack Voltage Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["PackVoltage_V"], bins=30, kde=True, color="#388e3c")
    plt.title("Pack Voltage Distribution")
    plt.xlabel("Pack Voltage (V)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pack_voltage_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Average Battery Temperature Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["AvgTemp_C"], bins=30, kde=True, color="#d95f02")
    plt.title("Average Battery Temperature Distribution")
    plt.xlabel("Average Temperature (°C)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "temperature_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Physics-Calibrated Feature Correlation Heatmap (now includes PowerError_kW)
    battery_features = [
        "SOC_%",
        "PackVoltage_V",
        "CellVoltage_V",
        "ChargeCurrent_A",
        "ChargePower_kW",
        "AvgTemp_C",
        "StateOfHealth_%",
        "InternalResistance_mOhm",
        "TempRange_C",
        "VoltageGap_V",
        "PowerCurrentRatio",
        "TempAboveAmbient_C",
        "PowerError_kW",
    ]
    active_corr_cols = [c for c in battery_features if c in df.columns]
    corr_matrix = df[active_corr_cols].corr()

    plt.figure(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.5,
    )
    plt.title("Physics-Informed Battery Features Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 5. Visual Proof of Spoofing: Cell Voltage vs. Reported SoC (Scenario A & B)
    if SPOOFED_A_PATH.exists() and SPOOFED_B_PATH.exists():
        df_a = pd.read_csv(SPOOFED_A_PATH)
        df_b = pd.read_csv(SPOOFED_B_PATH)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

        sns.scatterplot(
            data=df_a, x="CellVoltage_V", y="SOC_%", hue="Attack",
            palette={0: "#1f77b4", 1: "#d62728"}, style="Attack",
            alpha=0.8, s=55, ax=axes[0],
        )
        axes[0].set_title("Scenario A: Moderate Spoofing (±10%, ±15%, ±20% SoC)")
        axes[0].set_xlabel("Cell Voltage (V)")
        axes[0].set_ylabel("Reported SOC (%)")
        axes[0].legend(title="Class", labels=["Normal (0)", "Spoofed (1)"])

        sns.scatterplot(
            data=df_b, x="CellVoltage_V", y="SOC_%", hue="Attack",
            palette={0: "#1f77b4", 1: "#d62728"}, style="Attack",
            alpha=0.8, s=55, ax=axes[1],
        )
        axes[1].set_title("Scenario B: Aggressive Spoofing (±20%, ±30%, ±40% SoC)")
        axes[1].set_xlabel("Cell Voltage (V)")
        axes[1].legend(title="Class", labels=["Normal (0)", "Spoofed (1)"])

        plt.suptitle("Electrochemical Coupling Anomaly: Cell Voltage vs. Reported SoC", fontsize=13)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "soc_vs_voltage_spoofing.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved spoofing scatter visualization to {FIGURES_DIR / 'soc_vs_voltage_spoofing.png'}")

    print("EDA figures exported cleanly.")


if __name__ == "__main__":
    main()