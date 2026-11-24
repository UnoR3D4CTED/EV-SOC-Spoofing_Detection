import gc
import time
import warnings
import matplotlib
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from config import (
    FIGURES_DIR,
    MODELS_DIR,
    QUANTUM_FEATURES,
    RESULTS_DIR,
    SCENARIOS,
    SEED,
    ensure_directories,
    load_and_split,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)

N_QUBITS = len(QUANTUM_FEATURES)


def evaluate_qsvm(scenario):
    name = scenario["name"]
    suffix = scenario["suffix"]

    print(f"\n==========================================")
    print(f"Running QSVM ({N_QUBITS} Qubits): {name}")
    print(f"==========================================")

    _, X_train_raw, X_test_raw, y_train, y_test = load_and_split(
        scenario["dataset_path"], feature_cols=QUANTUM_FEATURES
    )

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    feature_map = zz_feature_map(
        feature_dimension=N_QUBITS,
        reps=2,
        entanglement="linear",
    )
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

    t0 = time.perf_counter()
    K_train = quantum_kernel.evaluate(x_vec=X_train)
    qsvm = SVC(kernel="precomputed", class_weight={0: 1.0, 1: 3.0}, C=2.0, random_state=SEED)
    qsvm.fit(K_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)
    predictions = qsvm.predict(K_test)
    decision_scores = qsvm.decision_function(K_test)
    inference_time = time.perf_counter() - t1

    # Cache trained artifacts & test predictions so ROC, SHAP, and app.py skip retraining
    joblib.dump(
        {
            "scaler": scaler,
            "X_train_raw": X_train_raw,
            "X_train_q": X_train,
            "y_train": y_train,
            "qsvm": qsvm,
            "K_train": K_train,
            "K_test": K_test,
            "features": QUANTUM_FEATURES,
        },
        MODELS_DIR / f"qsvm_artifacts{suffix}.joblib",
    )
    pd.DataFrame({
        "record_idx": X_test_raw.index,
        "y_test": y_test.values,
        "qsvm_pred": predictions,
        "qsvm_score": decision_scores,
    }).to_csv(MODELS_DIR / f"qsvm_test_predictions{suffix}.csv", index=False)

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, zero_division=0)
    rec = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, decision_scores)

    cm = confusion_matrix(y_test, predictions)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"Encoded Qubits: {QUANTUM_FEATURES}")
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
        cmap="Greens",
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
    )
    plt.title(f"QSVM Confusion Matrix ({name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"qsvm_confusion_matrix{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    del K_train, K_test, quantum_kernel
    gc.collect()

    return {
        "Scenario": name,
        "Model": "QSVM (4-Qubit ZZ)",
        "Selected_Features": ", ".join(QUANTUM_FEATURES),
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
    metrics = [evaluate_qsvm(s) for s in SCENARIOS]
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "qsvm_metrics_summary.csv", index=False)
    print(f"Cached QSVM models and saved summary to {RESULTS_DIR / 'qsvm_metrics_summary.csv'}")


if __name__ == "__main__":
    main()