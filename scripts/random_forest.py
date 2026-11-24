import time
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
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
    FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)


def evaluate_random_forest(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]
    subfolder = scenario["subfolder"]

    print(f"\n==========================================")
    print(f"Running Random Forest (16F): {name}")
    print(f"==========================================")

    _, X_train, X_test, y_train, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=FEATURES
    )

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        class_weight="balanced",
    )

    t0 = time.perf_counter()
    rf_model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = rf_model.predict(X_test)
    probabilities = rf_model.predict_proba(X_test)[:, 1]
    inference_time = time.perf_counter() - t1

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, zero_division=0)
    rec = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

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
        cmap="Blues",
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
    )
    plt.title(f"Random Forest Confusion Matrix ({name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"rf_confusion_matrix{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf_model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    print("Top 5 Most Important Features:")
    print(importance_df.head(5).to_string(index=False))
    importance_df.to_csv(subfolder / f"rf_feature_importance{suffix}.csv", index=False)

    return {
        "Scenario": name,
        "Model": "Random Forest (16F)",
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
    metrics = [evaluate_random_forest(s) for s in SCENARIOS]
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "rf_metrics_summary.csv", index=False)


if __name__ == "__main__":
    main()