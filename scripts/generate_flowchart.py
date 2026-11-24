import matplotlib
matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt

from config import FIGURES_DIR, ensure_directories


def draw_box(ax, x, y, w, h, title, lines, header_color, body_color="#f8fafc", border_color="#334155"):
    # Main rounded container
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor=body_color,
        edgecolor=border_color,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(box)

    # Header bar
    header_h = 2.6
    header = patches.FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor=header_color,
        edgecolor=border_color,
        linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(header)

    # Header title text
    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        color="white",
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    # Body bullet lines
    body_text = "\n".join(lines)
    ax.text(
        x + w / 2,
        y + (h - header_h) / 2,
        body_text,
        color="#0f172a",
        fontsize=8.2,
        ha="center",
        va="center",
        linespacing=1.45,
        zorder=4,
    )


def draw_arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color="#334155", lw=1.6),
        zorder=1,
    )


def main():
    ensure_directories()

    fig, ax = plt.subplots(figsize=(10.5, 13.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title Banner
    ax.text(
        50,
        98.5,
        "Hybrid Quantum-Classical EV BMS SoC Spoofing Detection Architecture",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        ha="center",
        va="center",
    )

    # Stage 1
    draw_box(
        ax,
        x=14,
        y=86.5,
        w=72,
        h=9.5,
        title="Stage 1: Data Ingestion & Baseline Electrochemical Calibration",
        lines=[
            "• Raw Kaggle EV Battery Charging & Thermal Runaway Dataset (500 records, 24 raw columns)",
            "• Calibrate baseline SOC_% to normalized CellVoltage_V (50%) & PackVoltage_V (30%) + N(0, 1.5) noise",
            "• Engineer 5 pre-spoofing features: TempRange_C, VoltageGap_V, PowerCurrentRatio, TempAboveAmbient_C, PowerError_kW",
        ],
        header_color="#1e3a8a",
    )
    draw_arrow(ax, (50, 86.2), (50, 82.8))

    # Stage 2
    draw_box(
        ax,
        x=14,
        y=71.5,
        w=72,
        h=11.0,
        title="Stage 2: Dual-Regime FDIA Simulation & Post-Spoofing Interaction Features",
        lines=[
            "• Inject 15% SoC spoofing prevalence (75 Attack = 1, 425 Normal = 0; SEED = 42) with boundary sign-flipping",
            "• Scenario A (Moderate): ±10%, ±15%, ±20% discrete offsets | Scenario B (Aggressive): ±20%, ±30%, ±40% offsets",
            "• Compute 3 post-spoofing coupling features: SOC_Voltage_Ratio, SOC_CellVoltage_Ratio, SOC_Current_Product (16 inputs)",
        ],
        header_color="#991b1b",
    )
    draw_arrow(ax, (50, 71.2), (50, 67.8))

    # Stage 3
    draw_box(
        ax,
        x=18,
        y=59.5,
        w=64,
        h=8.0,
        title="Stage 3: Stratified 80/20 Train–Test Partition (random_state = 42)",
        lines=[
            "• Training Set: 400 records (340 Normal, 60 Attack)  |  Unseen Test Set: 100 records (85 Normal, 15 Attack)",
            "• Ground-truth True_SOC_% archived for diagnostics and strictly excluded from all model inputs",
        ],
        header_color="#334155",
    )

    # Split connectors (Stage 3 -> 4A & 4B)
    ax.plot([50, 50], [59.2, 56.8], color="#334155", lw=1.6)
    ax.plot([26, 74], [56.8, 56.8], color="#334155", lw=1.6)
    draw_arrow(ax, (26, 56.8), (26, 54.3))
    draw_arrow(ax, (74, 56.8), (74, 54.3))

    # Stage 4A (Left Branch: Classical + Controls)
    draw_box(
        ax,
        x=4,
        y=37.0,
        w=44,
        h=17.0,
        title="Stage 4A: Classical Baselines & 4F Controls",
        lines=[
            "Full-Feature Baselines (16 Features):",
            "• Random Forest (balanced) & XGBoost (scale_pos_weight=5.67)",
            "• Isolation Forest (unsupervised, c=0.15) & Logistic Regression",
            "Matched Subspace & Physics Controls:",
            "• Classical RBF-SVM (4F), Random Forest (4F), XGBoost (4F)",
            "• Ridge Physics-Residual Estimator (trained on normal sensors)",
        ],
        header_color="#0f766e",
    )
    draw_arrow(ax, (26, 36.7), (26, 33.3))

    # Stage 4B (Right Branch: Quantum)
    draw_box(
        ax,
        x=52,
        y=37.0,
        w=44,
        h=17.0,
        title="Stage 4B: 4-Qubit QSVM Pipeline (Qiskit)",
        lines=[
            "SHAP-Guided 4-Feature Electrochemical Subspace:",
            "• SOC_%, CellVoltage_V, PackVoltage_V, SOC_CellVoltage_Ratio",
            "Leakage-Free Quantum State Encoding:",
            "• MinMaxScaler [0, 1] fitted strictly on X_train",
            "• 4-Qubit ZZFeatureMap (reps=2, linear entanglement)",
            "• Precomputed FidelityQuantumKernel + SVC (C=2.0, wt 1:3)",
        ],
        header_color="#4338ca",
    )
    draw_arrow(ax, (74, 36.7), (74, 33.3))

    # Stage 5A (Left Branch: Classical SHAP)
    draw_box(
        ax,
        x=4,
        y=21.5,
        w=44,
        h=11.5,
        title="Stage 5A: Classical SHAP Explainability",
        lines=[
            "• Exact shap.TreeExplainer on Random Forest (100 test records)",
            "• Probability-scale global beeswarm/bar attribution",
            "• Local waterfall audit on shared target attack record",
        ],
        header_color="#0f766e",
    )

    # Stage 5B (Right Branch: Quantum SHAP)
    draw_box(
        ax,
        x=52,
        y=21.5,
        w=44,
        h=11.5,
        title="Stage 5B: Quantum SHAP Explainability",
        lines=[
            "• Model-agnostic shap.KernelExplainer on QSVM margin",
            "• 33 stratified test records (15.2% prevalence) + 15 centroids",
            "• Aligned local waterfall on same target attack record",
        ],
        header_color="#4338ca",
    )

    # Merge connectors (Stage 5A & 5B -> Stage 6)
    ax.plot([26, 26], [21.2, 18.2], color="#334155", lw=1.6)
    ax.plot([74, 74], [21.2, 18.2], color="#334155", lw=1.6)
    ax.plot([26, 74], [18.2, 18.2], color="#334155", lw=1.6)
    draw_arrow(ax, (50, 18.2), (50, 15.3))

    # Stage 6 (Bottom: Evaluation & Dashboard)
    draw_box(
        ax,
        x=12,
        y=2.5,
        w=76,
        h=12.5,
        title="Stage 6: Cross-Paradigm Benchmarking & Interactive Streamlit Prototype (app.py)",
        lines=[
            "• Unified 8-Model Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC, FPR, Train & Inference Runtime",
            "• Real-Time Record Inspector: Classical Ensemble Risk Score, Live 4-Qubit QSVM Verdict, & Ridge Expected-SoC Drift",
            "• Operator Diagnostics: Live Local SHAP Waterfall, Telemetry Table, Confusion Matrices, ROC Curves, & Dual SHAP Tabs",
        ],
        header_color="#1e293b",
    )

    out_path = FIGURES_DIR / "system_architecture_flowchart.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved high-resolution flowchart to {out_path}")


if __name__ == "__main__":
    main()