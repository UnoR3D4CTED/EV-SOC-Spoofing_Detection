import time
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    ATTACK_FRACTION,
    FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)


def evaluate_isolation_forest(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]

    print(f"\n==========================================")
    print(f"Running Isolation Forest (16F): {name}")
    print(f"==========================================")

    _, X_train, X_test, _, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=FEATURES
    )

    iso_model = IsolationForest(
        n_estimators=200,
        contamination=ATTACK_FRACTION,
        random_state=SEED,
    )

    t0 = time.perf_counter()
    iso_model.fit(X_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    raw_preds = iso_model.predict(X_test)
    predictions = np.where(raw_preds == -1, 1, 0)
    anomaly_scores = -iso_model.decision_function(X_test)
    inference_time = time.perf_counter() - t1

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, zero_division=0)
    rec = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, anomaly_scores)

    cm = confusion_matrix(y_test, predictions)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"Accuracy:       {acc:.4f}")
    print(f"Precision:      {prec:.4f}")
    print(f"Recall:         {rec:.4f}")
    print(f"F1-Score:       {f1:.4f}")
    print(f"ROC-AUC:        {roc_auc:.4f}")
    print(f"False Pos Rate: {fpr:.4f}")
    print(f"Train Time:     {train_time:.4f} s | Inference Time: {inference_time:.4f} s\n")
    print(classification_report(y_test, predictions, zero_division=0))

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
    )
    plt.title(f"Isolation Forest Confusion Matrix ({name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"if_confusion_matrix{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "Scenario": name,
        "Model": "Isolation Forest (16F)",
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "FPR": fpr,
        "Train_Time_s": train_time,
        "Inference_Time_s": inference_time,
    }


def main():
    ensure_directories()
    metrics = [evaluate_isolation_forest(s) for s in SCENARIOS]
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "if_metrics_summary.csv", index=False)


if __name__ == "__main__":
    main()