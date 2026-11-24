import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from config import (
    FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)


def get_shared_target_record(y_test, suffix):
    """Select the highest-scoring QSVM attack record so RF & QSVM waterfalls match."""
    qsvm_preds_path = MODELS_DIR / f"qsvm_test_predictions{suffix}.csv"
    if qsvm_preds_path.exists():
        qdf = pd.read_csv(qsvm_preds_path)
        attacks = qdf[qdf["y_test"] == 1]
        if not attacks.empty:
            best_row = attacks.loc[attacks["qsvm_score"].idxmax()]
            rec_idx = int(best_row["record_idx"])
            if rec_idx in y_test.index:
                return rec_idx

    # Fallback if QSVM cache is not generated yet
    attack_indices = y_test[y_test == 1].index
    return int(attack_indices[0]) if len(attack_indices) > 0 else int(y_test.index[0])


def run_shap_analysis(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]
    subfolder = scenario["subfolder"]

    print(f"\n==========================================")
    print(f"Running Classical RF SHAP: {name}")
    print(f"==========================================")

    _, X_train, X_test, y_train, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=FEATURES
    )

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer(X_test)
    shap_attack = shap_values[:, :, 1]

    # 1. Global Beeswarm Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_attack, X_test, show=False)
    plt.title(f"SHAP Feature Attribution Summary ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_summary_rf{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Bar Plot
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_attack, show=False)
    plt.title(f"Mean |SHAP| Feature Importance ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_bar_rf{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Local Waterfall Plot aligned to the exact same attack record as QSVM SHAP
    target_record_idx = get_shared_target_record(y_test, suffix)
    sample_pos = X_test.index.get_loc(target_record_idx)
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_attack[sample_pos], max_display=10, show=False)
    plt.title(f"Random Forest Local SHAP Waterfall — Record #{target_record_idx} ({name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_waterfall_rf{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved aligned RF waterfall for Record #{target_record_idx}")

    # 4. Export Mean |SHAP| Importance CSV
    mean_abs_shap = np.abs(shap_attack.values).mean(axis=0)
    shap_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Mean_Abs_SHAP": mean_abs_shap,
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)

    shap_df.to_csv(subfolder / f"shap_feature_importance{suffix}.csv", index=False)
    print("Top 5 Features by Mean |SHAP|:")
    print(shap_df.head(5).to_string(index=False))


def main():
    ensure_directories()
    for scenario in SCENARIOS:
        run_shap_analysis(scenario)


if __name__ == "__main__":
    main()