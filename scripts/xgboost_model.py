import time
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config import (
    FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)


def evaluate_xgboost(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]
    subfolder = scenario["subfolder"]

    print(f"\n==========================================")
    print(f"Running XGBoost (16F): {name}")
    print(f"==========================================")

    _, X_train, X_test, y_train, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=FEATURES
    )

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    imbalance_ratio = neg_count / pos_count if pos_count > 0 else 1.0

    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=imbalance_ratio,
        random_state=SEED,
        eval_metric="logloss",
    )

    t0 = time.perf_counter()
    xgb_model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = xgb_model.predict(X_test)
    probabilities = xgb_model.predict_proba(X_test)[:, 1]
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
    plt.title(f"XGBoost Confusion Matrix ({name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"xgb_confusion_matrix{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": xgb_model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    print("Top 5 Most Important Features:")
    print(importance_df.head(5).to_string(index=False))
    importance_df.to_csv(subfolder / f"xgb_feature_importance{suffix}.csv", index=False)

    return {
        "Scenario": name,
        "Model": "XGBoost (16F)",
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
    metrics = [evaluate_xgboost(s) for s in SCENARIOS]
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "xgb_metrics_summary.csv", index=False)


if __name__ == "__main__":
    main()