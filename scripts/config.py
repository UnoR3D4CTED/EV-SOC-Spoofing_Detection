from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Resolve project root reliably regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DATASET_PATH = DATA_RAW_DIR / "EV_Battery_Charging_TR_Dataset_with_Notes.csv"

RESULTS_DIR = ROOT_DIR / "results"
MODERATE_DIR = RESULTS_DIR / "moderate"
AGGRESSIVE_DIR = RESULTS_DIR / "aggressive"
FIGURES_DIR = ROOT_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

PROCESSED_DATASET_PATH = RESULTS_DIR / "processed_dataset.csv"
SPOOFED_A_PATH = RESULTS_DIR / "spoofed_dataset.csv"
SPOOFED_B_PATH = RESULTS_DIR / "spoofed_dataset_B.csv"

# Unified reproducibility & split constants
SEED = 42
TEST_SIZE = 0.2
ATTACK_FRACTION = 0.15

# Complete 16-feature physics-informed space
FEATURES = [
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
    "SOC_Voltage_Ratio",
    "SOC_CellVoltage_Ratio",
    "SOC_Current_Product",
]

# SHAP-guided 4-qubit electrochemical subspace
QUANTUM_FEATURES = [
    "SOC_%",
    "CellVoltage_V",
    "PackVoltage_V",
    "SOC_CellVoltage_Ratio",
]

# Physical sensors strictly independent of reported SOC_% (for Ridge Expected-SoC estimator)
PHYSICAL_ONLY_COLS = [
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

SCENARIOS = [
    {
        "key": "moderate",
        "name": "Scenario A (Moderate)",
        "dataset_path": SPOOFED_A_PATH,
        "suffix": "",
        "subfolder": MODERATE_DIR,
    },
    {
        "key": "aggressive",
        "name": "Scenario B (Aggressive)",
        "dataset_path": SPOOFED_B_PATH,
        "suffix": "_B",
        "subfolder": AGGRESSIVE_DIR,
    },
]


def ensure_directories() -> None:
    """Create all required output directories safely."""
    for directory in (RESULTS_DIR, MODERATE_DIR, AGGRESSIVE_DIR, FIGURES_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_and_split(dataset_path: Path, feature_cols=None):
    """Load a spoofed CSV and return the exact stratified 80/20 split."""
    df = pd.read_csv(dataset_path)
    cols = feature_cols if feature_cols is not None else FEATURES
    active_features = [f for f in cols if f in df.columns]
    X = df[active_features]
    y = df["Attack"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    return df, X_train, X_test, y_train, y_test