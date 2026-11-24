import warnings
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import (
    ATTACK_FRACTION,
    FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    PHYSICAL_ONLY_COLS,
    QUANTUM_FEATURES,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)

warnings.filterwarnings("ignore")


def main():
    ensure_directories()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    for scenario, ax in zip(SCENARIOS, axes):
        name = scenario["name"]
        suffix = scenario["suffix"]
        qsvm_cache = MODELS_DIR / f"qsvm_test_predictions{suffix}.csv"

        if not qsvm_cache.exists():
            raise FileNotFoundError(
                f"Missing {qsvm_cache}. Run `python scripts/qsvm_model.py` first."
            )

        _, X_train, X_test, y_train, y_test = load_and_split(
            scenario["dataset_path"], feature_cols=FEATURES
        )

        # Shared 4-feature scaled view & class imbalance ratio
        q_scaler = MinMaxScaler(feature_range=(0, 1))
        X_tr_4f = q_scaler.fit_transform(X_train[QUANTUM_FEATURES])
        X_te_4f = q_scaler.transform(X_test[QUANTUM_FEATURES])
        ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        # 1. Cached 4-Qubit QSVM scores (instant)
        qsvm_df = pd.read_csv(qsvm_cache)
        qsvm_scores = qsvm_df["qsvm_score"].values

        # 2. Classical RBF-SVM (4F)
        rbf_svm = SVC(kernel="rbf", class_weight={0: 1.0, 1: 3.0}, C=2.0, random_state=SEED)
        rbf_svm.fit(X_tr_4f, y_train)
        rbf_scores = rbf_svm.decision_function(X_te_4f)

        # 3. Ridge Physics Residual (12 Physical Features)
        normal_train = X_train[y_train == 0]
        ridge = Ridge(alpha=1.0)
        ridge.fit(normal_train[PHYSICAL_ONLY_COLS], normal_train["SOC_%"])
        expected_soc = np.clip(ridge.predict(X_test[PHYSICAL_ONLY_COLS]), 0.0, 100.0)
        ridge_scores = np.abs(X_test["SOC_%"].values - expected_soc)

        # 4. Random Forest (4F Control)
        rf_4f = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED)
        rf_4f.fit(X_train[QUANTUM_FEATURES], y_train)
        rf_4f_scores = rf_4f.predict_proba(X_test[QUANTUM_FEATURES])[:, 1]

        # 5. XGBoost (4F Control)
        xgb_4f = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=ratio,
            random_state=SEED,
            eval_metric="logloss",
        )
        xgb_4f.fit(X_tr_4f, y_train)
        xgb_4f_scores = xgb_4f.predict_proba(X_te_4f)[:, 1]

        # 6. Random Forest (16F)
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED)
        rf.fit(X_train, y_train)
        rf_scores = rf.predict_proba(X_test)[:, 1]

        # 7. XGBoost (16F)
        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=ratio,
            random_state=SEED,
            eval_metric="logloss",
        )
        xgb.fit(X_train, y_train)
        xgb_scores = xgb.predict_proba(X_test)[:, 1]

        # 8. Isolation Forest (16F)
        iso = IsolationForest(n_estimators=200, contamination=ATTACK_FRACTION, random_state=SEED)
        iso.fit(X_train)
        iso_scores = -iso.decision_function(X_test)

        models = [
            ("QSVM (4-Qubit ZZ)", qsvm_scores, "#2ca02c", 2.6, "-"),
            ("Classical RBF-SVM (4F)", rbf_scores, "#d62728", 2.2, "--"),
            ("Ridge Physics Residual", ridge_scores, "#17becf", 2.0, "-."),
            ("XGBoost (4F)", xgb_4f_scores, "#1f77b4", 1.8, "--"),
            ("Random Forest (4F)", rf_4f_scores, "#ff7f0e", 1.8, "--"),
            ("XGBoost (16F)", xgb_scores, "#8c564b", 1.6, "-"),
            ("Random Forest (16F)", rf_scores, "#e377c2", 1.6, "-"),
            ("Isolation Forest (16F)", iso_scores, "#9467bd", 1.6, ":"),
        ]

        for label, scores, color, lw, ls in models:
            fpr, tpr, _ = roc_curve(y_test, scores)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=lw, linestyle=ls, label=f"{label} (AUC = {roc_auc:.4f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Chance (AUC = 0.5000)")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title(name)
        ax.legend(loc="lower right", fontsize=8.0)
        ax.grid(alpha=0.3)

    plt.suptitle("Classical, Control, and 4-Qubit QSVM ROC Curves (All 8 Models)", fontsize=14)
    plt.tight_layout()
    out_file = FIGURES_DIR / "roc_curves_comparison.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ROC comparison plot to {out_file}")


if __name__ == "__main__":
    main()