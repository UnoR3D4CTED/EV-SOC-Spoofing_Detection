import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
RESULTS_DIR = ROOT_DIR / "results"

PIPELINE_STEPS = [
    "feature_engineering.py",
    "spoof_generator_A.py",
    "spoof_generator_B.py",
    "explore_dataset.py",
    "random_forest.py",
    "xgboost_model.py",
    "isolation_forest.py",
    "classical_controls.py",
    "qsvm_model.py",
    "plot_roc_curves.py",
    "shap_analysis.py",
    "qsvm_shap.py",
    "generate_flowchart.py",
]


def has_qsvm_cache() -> bool:
    search_dirs = [d for d in (ROOT_DIR / "models", RESULTS_DIR) if d.exists()]
    artifacts = [p for d in search_dirs for p in d.glob("qsvm_artifacts*.joblib")]
    predictions = [p for d in search_dirs for p in d.glob("qsvm_test_predictions*.csv")]
    summary = RESULTS_DIR / "qsvm_metrics_summary.csv"

    if len(artifacts) >= 2 and len(predictions) >= 2 and summary.exists():
        return True

    print(
        f"Cache check details — artifacts: {len(artifacts)}/2, "
        f"predictions: {len(predictions)}/2, summary exists: {summary.exists()}"
    )
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the EV BMS SoC Spoofing Detection pipeline."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip qsvm_shap.py and reuse cached qsvm_model.py outputs if present.",
    )
    parser.add_argument(
        "--skip-qsvm-shap",
        action="store_true",
        help="Re-run qsvm_model.py but skip the ~3-hour qsvm_shap.py step.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steps = list(PIPELINE_STEPS)
    skipped = []

    if args.fast or args.skip_qsvm_shap:
        steps.remove("qsvm_shap.py")
        skipped.append("qsvm_shap.py")

    if args.fast:
        if has_qsvm_cache():
            steps.remove("qsvm_model.py")
            skipped.append("qsvm_model.py (using cached artifacts)")
        else:
            print(
                "Note: Cached QSVM artifacts not found; running qsvm_model.py so downstream scripts succeed."
            )

    print("Starting end-to-end EV BMS SoC Spoofing Detection pipeline...")
    if skipped:
        print(f"Skipped steps: {', '.join(skipped)}")
    print()

    total_start = time.perf_counter()
    total_steps = len(steps)

    for idx, script in enumerate(steps, start=1):
        script_path = SCRIPTS_DIR / script
        print(f"[{idx}/{total_steps}] Running {script}...")
        step_start = time.perf_counter()
        subprocess.run([sys.executable, str(script_path)], check=True)
        elapsed = time.perf_counter() - step_start
        print(f"    Completed {script} in {elapsed:.2f} s\n")

    total_elapsed = time.perf_counter() - total_start
    print(f"All {total_steps} pipeline scripts completed in {total_elapsed:.2f} s.")
    print("Launch the interactive dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()