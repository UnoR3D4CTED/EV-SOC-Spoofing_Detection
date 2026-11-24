import time
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import (
    FEATURES,
    FIGURES_DIR,
    PHYSICAL_ONLY_COLS,
    QUANTUM_FEATURES,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)

RIDGE_DRIFT_THRESHOLD = 8.0  # Matches app.py physics-residual trigger


def _score_row(scenario_name, model_name, y_test, preds, scores, train_time, inf_time):
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    return (
        {
            "Scenario": scenario_name,
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
            "F1_Score": f1_score(y_test, preds, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, scores),
            "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "Train_Time_s": train_time,
            "Inference_Time_s": inf_time,
        },
        cm,
    )


def _save_cm(cm, title, filename, cmap="Oranges"):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_controls(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]
    rows = []

    print(f"\n==========================================")
    print(f"Running 4-Feature & Physics Controls: {name}")
    print(f"==========================================")

    _, X_train_full, X_test_full, y_train, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=FEATURES
    )

    X_train_4f = X_train_full[QUANTUM_FEATURES]
    X_test_4f = X_test_full[QUANTUM_FEATURES]

    # 1. Classical RBF-SVM (4F) — exact matched control for 4-Qubit QSVM
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_s = scaler.fit_transform(X_train_4f)
    X_test_s = scaler.transform(X_test_4f)

    t0 = time.perf_counter()
    rbf_svm = SVC(kernel="rbf", class_weight={0: 1.0, 1: 3.0}, C=2.0, random_state=SEED)
    rbf_svm.fit(X_train_s, y_train)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = rbf_svm.predict(X_test_s)
    scores = rbf_svm.decision_function(X_test_s)
    t_inf = time.perf_counter() - t1

    row, cm = _score_row(name, "Classical RBF-SVM (4F)", y_test, preds, scores, t_train, t_inf)
    rows.append(row)
    _save_cm(cm, f"Classical RBF-SVM (4F) Confusion Matrix ({name})", f"rbf_svm_4f_confusion_matrix{suffix}.png")

    # 2. Random Forest (4F)
    t0 = time.perf_counter()
    rf_4f = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED)
    rf_4f.fit(X_train_4f, y_train)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = rf_4f.predict(X_test_4f)
    scores = rf_4f.predict_proba(X_test_4f)[:, 1]
    t_inf = time.perf_counter() - t1

    row, _ = _score_row(name, "Random Forest (4F)", y_test, preds, scores, t_train, t_inf)
    rows.append(row)

    # 3. XGBoost (4F)
    imbalance_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    t0 = time.perf_counter()
    xgb_4f = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=imbalance_ratio,
        random_state=SEED,
        eval_metric="logloss",
    )
    xgb_4f.fit(X_train_4f, y_train)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = xgb_4f.predict(X_test_4f)
    scores = xgb_4f.predict_proba(X_test_4f)[:, 1]
    t_inf = time.perf_counter() - t1

    row, _ = _score_row(name, "XGBoost (4F)", y_test, preds, scores, t_train, t_inf)
    rows.append(row)

    # 4. Ridge Physics-Residual Detector (trained strictly on normal physical sensors)
    normal_train = X_train_full[y_train == 0]
    t0 = time.perf_counter()
    ridge = Ridge(alpha=1.0)
    ridge.fit(normal_train[PHYSICAL_ONLY_COLS], normal_train["SOC_%"])
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    expected_soc = np.clip(ridge.predict(X_test_full[PHYSICAL_ONLY_COLS]), 0.0, 100.0)
    abs_drift = np.abs(X_test_full["SOC_%"].values - expected_soc)
    preds = (abs_drift >= RIDGE_DRIFT_THRESHOLD).astype(int)
    t_inf = time.perf_counter() - t1

    row, cm = _score_row(name, "Ridge Physics Residual", y_test, preds, abs_drift, t_train, t_inf)
    rows.append(row)
    _save_cm(cm, f"Ridge Physics Residual Confusion Matrix ({name})", f"ridge_confusion_matrix{suffix}.png", cmap="YlGnBu")

    out_df = pd.DataFrame(rows)
    print(out_df[["Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "FPR"]].to_string(index=False))
    return rows


def main():
    ensure_directories()
    all_rows = []
    for scenario in SCENARIOS:
        all_rows.extend(evaluate_controls(scenario))
    out_path = RESULTS_DIR / "classical_controls_summary.csv"
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    print(f"\nSaved classical control benchmarks to {out_path}")


if __name__ == "__main__":
    main()