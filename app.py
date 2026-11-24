import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.config import (
    FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    PHYSICAL_ONLY_COLS,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    load_and_split,
)

st.set_page_config(
    page_title="EV BMS SoC Spoofing Detection Dashboard",
    layout="wide",
)

st.title("⚡ Hybrid Quantum-Classical EV Battery SoC Spoofing Detection")
st.markdown(
    "Real-time Battery Management System (BMS) intrusion detection, dual-stage SHAP sensor attribution, "
    "and Classical vs. 4-Feature Control vs. 4-Qubit QSVM benchmarking."
)

# Sidebar Controls
st.sidebar.header("Scenario & Record Controls")
scenario_map = {s["name"]: s for s in SCENARIOS}
scenario_name = st.sidebar.selectbox(
    "Select Attack Scenario Dataset",
    list(scenario_map.keys()),
)
scenario_cfg = scenario_map[scenario_name]
dataset_path = scenario_cfg["dataset_path"]
fig_suffix = scenario_cfg["suffix"]


@st.cache_resource
def load_inspector_pipeline(path_str: str):
    """Train lightweight classical models and physics estimator for real-time inspection."""
    df, X_train, X_test, y_train, y_test = load_and_split(Path(path_str), feature_cols=FEATURES)

    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced")
    rf.fit(X_train, y_train)

    imbalance_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=imbalance_ratio,
        random_state=SEED,
        eval_metric="logloss",
    )
    xgb.fit(X_train, y_train)

    normal_train = X_train[y_train == 0]
    soc_estimator = Ridge(alpha=1.0)
    soc_estimator.fit(normal_train[PHYSICAL_ONLY_COLS], normal_train["SOC_%"])

    explainer = shap.TreeExplainer(rf)
    return df, rf, xgb, soc_estimator, explainer, X_test, y_test


@st.cache_data
def load_qsvm_cache(suffix: str):
    cache_path = MODELS_DIR / f"qsvm_test_predictions{suffix}.csv"
    if not cache_path.exists():
        return None
    return pd.read_csv(cache_path).set_index("record_idx")


@st.cache_data
def load_unified_benchmarks(selected_scenario: str):
    summary_files = [
        RESULTS_DIR / "rf_metrics_summary.csv",
        RESULTS_DIR / "xgb_metrics_summary.csv",
        RESULTS_DIR / "if_metrics_summary.csv",
        RESULTS_DIR / "classical_controls_summary.csv",
        RESULTS_DIR / "qsvm_metrics_summary.csv",
    ]
    missing = [p.name for p in summary_files if not p.exists()]
    frames = [pd.read_csv(p) for p in summary_files if p.exists()]
    if not frames:
        return pd.DataFrame(), missing

    df_all = pd.concat(frames, ignore_index=True)
    df_scen = df_all[df_all["Scenario"] == selected_scenario].copy()
    cols = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "FPR",
        "Train_Time_s",
        "Inference_Time_s",
    ]
    active_cols = [c for c in cols if c in df_scen.columns]
    df_scen = df_scen[active_cols].sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    return df_scen, missing


if not dataset_path.exists():
    st.error(f"Dataset not found at `{dataset_path}`. Please run `python run_all.py` first.")
    st.stop()

df, rf, xgb, soc_estimator, explainer, X_test, y_test = load_inspector_pipeline(str(dataset_path))
qsvm_cache = load_qsvm_cache(fig_suffix)
metrics_df, missing_csvs = load_unified_benchmarks(scenario_name)

# Precompute test-set alert flags for accurate sidebar filtering
rf_all_probs = rf.predict_proba(X_test)[:, 1]
xgb_all_probs = xgb.predict_proba(X_test)[:, 1]
ensemble_risks = (rf_all_probs + xgb_all_probs) / 2.0
expected_all_socs = np.clip(soc_estimator.predict(X_test[PHYSICAL_ONLY_COLS]), 0.0, 100.0)
soc_all_deltas = X_test["SOC_%"].values - expected_all_socs
classical_alert_mask = (ensemble_risks >= 0.40) | (np.abs(soc_all_deltas) >= 8.0)

# --- SECTION 1: REAL-TIME RECORD INSPECTOR ---
st.header("1. Real-Time Charging Record Inspector")

filter_mode = st.sidebar.radio(
    "Filter Test Set Records:",
    (
        "Ground Truth: Spoofed (Attack = 1)",
        "Ground Truth: Normal (Attack = 0)",
        "Flagged by Hybrid Classical / Physics Rule",
        "Flagged by 4-Qubit QSVM",
        "All Test Records",
    ),
)

if filter_mode == "Ground Truth: Spoofed (Attack = 1)":
    indices = y_test[y_test == 1].index.tolist()
elif filter_mode == "Ground Truth: Normal (Attack = 0)":
    indices = y_test[y_test == 0].index.tolist()
elif filter_mode == "Flagged by Hybrid Classical / Physics Rule":
    indices = X_test.index[classical_alert_mask].tolist()
elif filter_mode == "Flagged by 4-Qubit QSVM":
    if qsvm_cache is not None:
        indices = qsvm_cache[qsvm_cache["qsvm_pred"] == 1].index.tolist()
    else:
        st.sidebar.warning("QSVM cache missing. Showing all test records.")
        indices = X_test.index.tolist()
else:
    indices = X_test.index.tolist()

if not indices:
    st.info("No test records match the current filter. Showing all test records instead.")
    indices = X_test.index.tolist()

selected_idx = st.sidebar.selectbox("Select Test Record Index", indices)

record = X_test.loc[[selected_idx]]
true_label = int(y_test.loc[selected_idx])

rf_prob = float(rf.predict_proba(record)[0, 1])
xgb_prob = float(xgb.predict_proba(record)[0, 1])
risk_score = (rf_prob + xgb_prob) / 2.0

reported_soc = float(record["SOC_%"].values[0])
expected_soc = float(np.clip(soc_estimator.predict(record[PHYSICAL_ONLY_COLS])[0], 0.0, 100.0))
soc_delta = reported_soc - expected_soc
is_alert = risk_score >= 0.40 or abs(soc_delta) >= 8.0

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    status_label = "🚨 SPOOFED" if is_alert else "✅ NORMAL"
    st.metric(
        "Classical / Physics Status",
        status_label,
        f"Truth: {'Attack (1)' if true_label == 1 else 'Normal (0)'}",
    )
with c2:
    st.metric(
        "Ensemble Risk Score",
        f"{risk_score * 100:.1f}%",
        f"RF: {rf_prob * 100:.0f}% | XGB: {xgb_prob * 100:.0f}%",
    )
with c3:
    if qsvm_cache is not None and selected_idx in qsvm_cache.index:
        q_pred = int(qsvm_cache.loc[selected_idx, "qsvm_pred"])
        q_margin = float(qsvm_cache.loc[selected_idx, "qsvm_score"])
        q_label = "🚨 SPOOFED" if q_pred == 1 else "✅ NORMAL"
        st.metric("4-Qubit QSVM Verdict", q_label, f"Margin: {q_margin:+.3f}")
    else:
        st.metric("4-Qubit QSVM Verdict", "N/A", "Run qsvm_model.py")
with c4:
    true_soc_val = (
        float(df.loc[selected_idx, "True_SOC_%"])
        if "True_SOC_%" in df.columns
        else expected_soc
    )
    st.metric("Reported SoC (%)", f"{reported_soc:.2f}%", f"Pre-Spoof: {true_soc_val:.2f}%")
with c5:
    st.metric(
        "Physics Expected SoC",
        f"{expected_soc:.2f}%",
        f"{soc_delta:+.2f}% Drift",
        delta_color="inverse",
    )

# --- SECTION 2: SENSOR INCONSISTENCIES & SHAP WATERFALL ---
st.header("2. Physical Sensor Inconsistencies (SHAP Attribution)")
col_left, col_right = st.columns([1.35, 1])

with col_left:
    st.subheader(f"Record #{selected_idx} Feature Contributions (Random Forest)")
    shap_val = explainer(record)
    fig, _ = plt.subplots(figsize=(8, 5))
    shap.plots.waterfall(shap_val[0, :, 1], max_display=8, show=False)
    plt.title(f"SHAP Spoofing Attribution (Record #{selected_idx})")
    st.pyplot(fig)
    plt.close(fig)

with col_right:
    st.subheader("Selected Record Telemetry")
    st.dataframe(
        record.T.rename(columns={selected_idx: "Value"}).style.format("{:.4f}"),
        width="stretch",
        height=380,
    )

# --- SECTION 3: CLASSICAL, CONTROL & QUANTUM-CLASSICAL BENCHMARK ---
st.header("3. Classical, 4-Feature Control, and 4-Qubit QSVM Benchmark")

if missing_csvs:
    st.warning(
        f"Missing benchmark CSV file(s): {', '.join(missing_csvs)}. "
        "Run `python run_all.py` to populate all 8 models."
    )

if not metrics_df.empty:
    st.dataframe(
        metrics_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1_Score": "{:.4f}",
            "ROC_AUC": "{:.4f}",
            "FPR": "{:.4f}",
            "Train_Time_s": "{:.4f}",
            "Inference_Time_s": "{:.4f}",
        })
        .highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
            color="#0f5132",
        )
        .highlight_min(subset=["FPR"], color="#0f5132"),
        width="stretch",
    )

st.subheader("Confusion Matrices Across Architectures")
cm_rows = [
    [
        ("Random Forest (16F)", FIGURES_DIR / f"rf_confusion_matrix{fig_suffix}.png"),
        ("XGBoost (16F)", FIGURES_DIR / f"xgb_confusion_matrix{fig_suffix}.png"),
        ("Isolation Forest (16F)", FIGURES_DIR / f"if_confusion_matrix{fig_suffix}.png"),
    ],
    [
        ("Classical RBF-SVM (4F)", FIGURES_DIR / f"rbf_svm_4f_confusion_matrix{fig_suffix}.png"),
        ("Ridge Physics Residual", FIGURES_DIR / f"ridge_confusion_matrix{fig_suffix}.png"),
        ("QSVM (4-Qubit ZZ)", FIGURES_DIR / f"qsvm_confusion_matrix{fig_suffix}.png"),
    ],
]

for row_items in cm_rows:
    cols = st.columns(3)
    for col, (title, path) in zip(cols, row_items):
        with col:
            st.markdown(f"**{title}**")
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.info(f"Missing `{path.name}`")

roc_path = FIGURES_DIR / "roc_curves_comparison.png"
if roc_path.exists():
    st.subheader("ROC Curve Comparison (Scenario A & Scenario B)")
    st.image(str(roc_path), width="stretch")

# --- SECTION 4: HYBRID SHAP EXPLAINABILITY (QSVM KERNEL VS RF TREE) ---
st.header("4. Dual-Stage Explainability: 4-Qubit QSVM KernelExplainer vs. Classical TreeExplainer")

tab_qsvm, tab_rf = st.tabs([
    f"⚛️ 4-Qubit QSVM (KernelExplainer — {scenario_name})",
    f"🌲 Random Forest (TreeExplainer — {scenario_name})",
])

with tab_qsvm:
    st.markdown(
        "**Direct Quantum Decision Boundary Audit:** Model-agnostic `shap.KernelExplainer` applied to the "
        "cached 4-qubit `FidelityQuantumKernel` (`ZZFeatureMap`, `reps=2`, linear entanglement) across a "
        "prevalence-matched stratified test sample (15.2% attacks) over the 4 coupled electrochemical features "
        "(`SOC_%`, `CellVoltage_V`, `PackVoltage_V`, `SOC_CellVoltage_Ratio`)."
    )
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        q_bar_path = FIGURES_DIR / f"shap_bar_qsvm{fig_suffix}.png"
        if q_bar_path.exists():
            st.image(str(q_bar_path), caption="Global Mean |SHAP| Feature Attribution (QSVM)", width="stretch")
    with q_col2:
        q_sum_path = FIGURES_DIR / f"shap_summary_qsvm{fig_suffix}.png"
        if q_sum_path.exists():
            st.image(str(q_sum_path), caption="Global SHAP Beeswarm Distribution (QSVM)", width="stretch")

    q_wat_path = FIGURES_DIR / f"shap_waterfall_qsvm{fig_suffix}.png"
    if q_wat_path.exists():
        st.image(
            str(q_wat_path),
            caption="Local Single-Record Quantum Decision Margin Breakdown (Aligned Target Record)",
            width="stretch",
        )

with tab_rf:
    st.markdown(
        "**Full 16-Feature Classical Baseline Audit:** Exact `shap.TreeExplainer` across all 8 raw sensors and "
        "8 physics-informed features on the 100-record test split, with local waterfall aligned to the same "
        "charging session audited by the QSVM."
    )
    rf_col1, rf_col2 = st.columns(2)
    with rf_col1:
        rf_bar_path = FIGURES_DIR / f"shap_bar_rf{fig_suffix}.png"
        if rf_bar_path.exists():
            st.image(str(rf_bar_path), caption="Global Mean |SHAP| Feature Attribution (Random Forest)", width="stretch")
    with rf_col2:
        rf_sum_path = FIGURES_DIR / f"shap_summary_rf{fig_suffix}.png"
        if rf_sum_path.exists():
            st.image(str(rf_sum_path), caption="Global SHAP Beeswarm Distribution (Random Forest)", width="stretch")

    rf_wat_path = FIGURES_DIR / f"shap_waterfall_rf{fig_suffix}.png"
    if rf_wat_path.exists():
        st.image(
            str(rf_wat_path),
            caption="Local Single-Record Classical Probability Breakdown (Aligned Target Record)",
            width="stretch",
        )