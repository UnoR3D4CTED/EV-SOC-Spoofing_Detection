# Hybrid Quantum-Classical Detection of Battery State-of-Charge Spoofing Attacks During EV Charging

An interpretable cyber-physical intrusion detection framework and interactive Streamlit dashboard for detecting State-of-Charge (**SoC**) False Data Injection Attacks (**FDIAs**) during Electric Vehicle (**EV**) charging sessions.

This repository benchmarks full-feature classical baselines (**Random Forest**, **XGBoost**, **Isolation Forest**), matched 4-feature classical controls (**Classical RBF-SVM**, **Random Forest-4F**, **XGBoost-4F**, and a **Ridge Physics-Residual** detector), and a **4-Qubit Quantum Support Vector Machine (QSVM)** implemented in Qiskit (`ZZFeatureMap` + `FidelityQuantumKernel`), paired with dual-stage **SHAP** explainability (`TreeExplainer` and `KernelExplainer`).

---

## System Architecture

![System Architecture Flowchart](figures/system_architecture_flowchart.png)

1. **Electrochemical Calibration & Physics Feature Engineering (`scripts/feature_engineering.py`):** Recalibrates baseline `SOC_%` across 500 charging sessions to follow physical cell and pack voltage coupling (`50%` normalized `CellVoltage_V`, `30%` normalized `PackVoltage_V`, `20%` residual variability + $\mathcal{N}(0, 1.5^2)$ sensor noise) and engineers 5 pre-spoofing electrical/thermal features (`TempRange_C`, `VoltageGap_V`, `PowerCurrentRatio`, `TempAboveAmbient_C`, `PowerError_kW`).
2. **Dual-Regime FDIA Simulation (`scripts/spoof_generator_A.py`, `scripts/spoof_generator_B.py`):** Injects discrete step-offset SoC spoofing at **15% prevalence** (75 spoofed, 425 normal; unified `SEED = 42`) with boundary sign-flipping across **Scenario A (Moderate: ±10%, ±15%, ±20%)** and **Scenario B (Aggressive: ±20%, ±30%, ±40%)**, followed by 3 post-spoofing coupling ratios (`SOC_Voltage_Ratio`, `SOC_CellVoltage_Ratio`, `SOC_Current_Product`).
3. **Stratified 80/20 Evaluation (`scripts/config.py`):** Evaluates all 8 models on the identical unseen test split (400 training / 100 testing; 85 Normal, 15 Attack), excluding `True_SOC_%` from all inputs.
4. **4-Qubit QSVM & Matched Controls (`scripts/qsvm_model.py`, `scripts/classical_controls.py`):** Encodes the 4 SHAP-guided electrochemical features (`SOC_%`, `CellVoltage_V`, `PackVoltage_V`, `SOC_CellVoltage_Ratio`) into a 4-qubit `ZZFeatureMap` (`reps=2`, linear entanglement) with precomputed Gram matrix caching (`models/`), benchmarked directly against matched 4-feature classical controls.
5. **Aligned Dual-Stage SHAP (`scripts/shap_analysis.py`, `scripts/qsvm_shap.py`):** Audits global feature attributions and aligned single-record local waterfalls (**Record #495** in Scenario A; **Record #440** in Scenario B) across both paradigms.
6. **Operator Prototype (`app.py`):** Interactive Streamlit dashboard featuring real-time ensemble risk scoring, live cached 4-qubit QSVM verdicts, `Ridge` physics-expected SoC drift, local SHAP waterfalls, and cross-model benchmarks.

---

## Empirical Benchmark Results (Unseen Test Set, $N = 100$)

### Scenario A — Moderate Spoofing (`±10%`, `±15%`, `±20%` SoC Offsets)

| Model | Features | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | Train (s) | Inference (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical RBF-SVM (4F)** | 4 | **0.9300** | **0.9000** | 0.6000 | **0.7200** | 0.9412 | **0.0118** | 0.0043 | 0.0018 |
| **Ridge Physics Residual** | 12 (Phys.) | 0.8300 | 0.4688 | **1.0000** | 0.6383 | **0.9631** | 0.2000 | 0.0130 | **0.0016** |
| **Random Forest (4F)** | 4 | 0.8200 | 0.3846 | 0.3333 | 0.3571 | 0.6875 | 0.0941 | 0.0616 | 0.0058 |
| **Random Forest (16F)** | 16 | 0.8600 | 0.6000 | 0.2000 | 0.3000 | 0.5859 | 0.0235 | 0.0780 | 0.0062 |
| **XGBoost (16F)** | 16 | 0.8000 | 0.3077 | 0.2667 | 0.2857 | 0.6086 | 0.1059 | 0.1106 | 0.0020 |
| **XGBoost (4F)** | 4 | 0.7700 | 0.2500 | 0.2667 | 0.2581 | 0.5906 | 0.1412 | 0.1030 | 0.0029 |
| **QSVM (4-Qubit ZZ)** | 4 | 0.8200 | 0.3333 | 0.2000 | 0.2500 | 0.7114 | 0.0706 | 162.5535 | 82.4340 |
| **Isolation Forest (16F)** | 16 | 0.7500 | 0.2222 | 0.2667 | 0.2424 | 0.6243 | 0.1647 | 0.1018 | 0.0116 |

### Scenario B — Aggressive Spoofing (`±20%`, `±30%`, `±40%` SoC Offsets)

| Model | Features | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | Train (s) | Inference (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical RBF-SVM (4F)** | 4 | **0.9800** | **1.0000** | 0.8667 | **0.9286** | **1.0000** | **0.0000** | **0.0012** | **0.0006** |
| **QSVM (4-Qubit ZZ)** | 4 | 0.9500 | **1.0000** | 0.6667 | 0.8000 | 0.9851 | **0.0000** | 160.3028 | 78.2208 |
| **XGBoost (4F)** | 4 | 0.9200 | 0.8182 | 0.6000 | 0.6923 | 0.9522 | 0.0235 | 0.0844 | 0.0016 |
| **Ridge Physics Residual** | 12 (Phys.) | 0.8300 | 0.4688 | **1.0000** | 0.6383 | **1.0000** | 0.2000 | 0.0013 | 0.0009 |
| **Random Forest (4F)** | 4 | 0.8900 | 0.7000 | 0.4667 | 0.5600 | 0.9506 | 0.0353 | 0.0638 | 0.0057 |
| **Random Forest (16F)** | 16 | 0.8900 | 0.7500 | 0.4000 | 0.5217 | 0.8933 | 0.0235 | 0.0739 | 0.0060 |
| **XGBoost (16F)** | 16 | 0.8700 | 0.6250 | 0.3333 | 0.4348 | 0.9035 | 0.0353 | 0.0876 | 0.0018 |
| **Isolation Forest (16F)** | 16 | 0.8000 | 0.3529 | 0.4000 | 0.3750 | 0.7969 | 0.1294 | 0.0983 | 0.0114 |

---

## Repository Structure

```text
EV-SOC-Spoofing_Detection/
├── app.py                        # Interactive Streamlit BMS operator dashboard
├── run_all.py                    # End-to-end sequential pipeline runner
├── requirements.txt              # Top-level Python dependencies
├── data/raw/                     # Raw EV Battery Charging & Thermal Runaway CSV
├── scripts/
│   ├── config.py                 # Centralized paths, features, SEED=42, and 80/20 split
│   ├── feature_engineering.py    # Electrochemical SoC calibration & pre-spoof features
│   ├── spoof_generator_A.py      # Scenario A (±10/15/20%) FDIA simulator
│   ├── spoof_generator_B.py      # Scenario B (±20/30/40%) FDIA simulator
│   ├── explore_dataset.py        # EDA distributions, correlation heatmap, & scatter plots
│   ├── random_forest.py          # 16-feature balanced Random Forest baseline
│   ├── xgboost_model.py          # 16-feature weighted XGBoost baseline
│   ├── isolation_forest.py       # 16-feature unsupervised Isolation Forest baseline
│   ├── classical_controls.py     # Matched 4F RBF-SVM, RF-4F, XGB-4F, & Ridge controls
│   ├── qsvm_model.py             # 4-qubit ZZFeatureMap QSVM + joblib/CSV caching
│   ├── plot_roc_curves.py        # Combined 8-model ROC curve comparison
│   ├── shap_analysis.py          # Classical RF TreeExplainer & aligned local waterfall
│   ├── qsvm_shap.py              # Prevalence-matched QSVM KernelExplainer & waterfall
│   └── generate_flowchart.py     # High-resolution system architecture diagram generator
├── models/                       # Cached QSVM test predictions (.csv) & Gram artifacts
├── results/                      # Benchmark metric summaries & SHAP feature rankings
└── figures/                      # Publication-ready 300-DPI plots & confusion matrices
```

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive Streamlit dashboard immediately using precomputed results
streamlit run app.py

# 4. (Optional) Regenerate pipeline artifacts
python run_all.py --fast            # ~45 s: rebuilds classical models, plots, & RF SHAP using cached QSVM artifacts
python run_all.py --skip-qsvm-shap  # ~9 min: retrains 4-qubit QSVM & all classical scripts (skips QSVM KernelExplainer)
python run_all.py                   # ~3.2 hr: full 13-script reproduction including exact quantum KernelExplainer SHAP
```