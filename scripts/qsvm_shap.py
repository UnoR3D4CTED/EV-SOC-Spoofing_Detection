import gc
import warnings
import matplotlib
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel

from config import (
    FIGURES_DIR,
    MODELS_DIR,
    QUANTUM_FEATURES,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)

warnings.filterwarnings("ignore")


def run_qsvm_shap(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]
    subfolder = scenario["subfolder"]

    print(f"\n==========================================")
    print(f"Running Cached 4-Qubit QSVM SHAP: {name}")
    print(f"==========================================")

    artifact_path = MODELS_DIR / f"qsvm_artifacts{suffix}.joblib"
    preds_path = MODELS_DIR / f"qsvm_test_predictions{suffix}.csv"
    if not artifact_path.exists() or not preds_path.exists():
        raise FileNotFoundError(
            f"Missing QSVM cache at {artifact_path}. Run `python scripts/qsvm_model.py` first."
        )

    # Load cached QSVM, scaler, and training quantum inputs (skips 400x400 K_train rebuild)
    artifacts = joblib.load(artifact_path)
    scaler = artifacts["scaler"]
    X_train_raw = artifacts["X_train_raw"]
    X_train_q = artifacts["X_train_q"]
    qsvm = artifacts["qsvm"]

    _, _, X_test, _, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=QUANTUM_FEATURES
    )

    fmap = zz_feature_map(feature_dimension=len(QUANTUM_FEATURES), reps=2, entanglement="linear")
    qkernel = FidelityQuantumKernel(feature_map=fmap)

    def qsvm_predict_fn(X_raw):
        X_df = pd.DataFrame(X_raw, columns=QUANTUM_FEATURES)
        X_scaled = scaler.transform(X_df)
        K_eval = qkernel.evaluate(x_vec=X_scaled, y_vec=X_train_q)
        return qsvm.decision_function(K_eval)

    # Identify the shared target attack record (highest-scoring attack in test set)
    qdf = pd.read_csv(preds_path)
    attacks_df = qdf[qdf["y_test"] == 1]
    target_record_idx = int(attacks_df.loc[attacks_df["qsvm_score"].idxmax(), "record_idx"])

    # Stratified prevalence-matched sample: 5 attacks (including target) + 28 normal = 33 (15.15%)
    rng = np.random.default_rng(SEED)
    other_attacks = [idx for idx in y_test[y_test == 1].index if idx != target_record_idx]
    sampled_attacks = [target_record_idx] + rng.choice(
        other_attacks, size=min(4, len(other_attacks)), replace=False
    ).tolist()
    sampled_normals = rng.choice(
        y_test[y_test == 0].index.values, size=min(28, (y_test == 0).sum()), replace=False
    ).tolist()

    sample_indices = sampled_attacks + sampled_normals
    X_explain = X_test.loc[sample_indices]

    print(
        f"1. Running KernelExplainer on {len(X_explain)} stratified test records "
        f"({len(sampled_attacks)} attacks, {len(sampled_normals)} normal — "
        f"{len(sampled_attacks)/len(X_explain)*100:.1f}% prevalence)..."
    )
    background = shap.kmeans(X_train_raw, 15)
    explainer = shap.KernelExplainer(qsvm_predict_fn, background)
    shap_values = explainer.shap_values(X_explain)

    # 2. Save Mean |SHAP| Feature Importance CSV
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        "Feature": QUANTUM_FEATURES,
        "Mean_Abs_SHAP": mean_abs_shap,
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)
    imp_df.to_csv(subfolder / f"shap_qsvm_importance{suffix}.csv", index=False)
    print("\nQSVM Mean |SHAP| Feature Rankings:")
    print(imp_df.to_string(index=False))

    exp = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(X_explain), explainer.expected_value),
        data=X_explain.values,
        feature_names=QUANTUM_FEATURES,
    )

    # 3. Global Summary Beeswarm Plot
    fig = plt.figure(figsize=(8, 4.5))
    shap.summary_plot(shap_values, X_explain, show=False)
    plt.title(f"4-Qubit QSVM SHAP Summary ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_summary_qsvm{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Global Bar Plot
    fig = plt.figure(figsize=(8, 4.5))
    shap.plots.bar(exp, show=False)
    plt.title(f"4-Qubit QSVM Mean |SHAP| Importance ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_bar_qsvm{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Local Waterfall Plot for the exact same shared target record (index 0 in X_explain)
    fig = plt.figure(figsize=(8, 4.5))
    shap.plots.waterfall(exp[0], show=False)
    plt.title(f"4-Qubit QSVM Local SHAP Waterfall — Record #{target_record_idx} ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_waterfall_qsvm{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved aligned QSVM waterfall for Record #{target_record_idx}")

    del qkernel, explainer
    gc.collect()


def main():
    ensure_directories()
    for scenario in SCENARIOS:
        run_qsvm_shap(scenario)
    print("\nAll 6 aligned QSVM SHAP figures and 2 CSV summaries generated successfully!")


if __name__ == "__main__":
    main()