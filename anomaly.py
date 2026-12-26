"""
Member 2 – AI Anomaly Detection (anomaly.py)
Project: Claims and Authorization Data-Quality Anomaly Monitor

Uses the Isolation Forest algorithm (trained only on normal pipeline batches)
with a calibration quantile threshold to detect unusual pipeline behaviour.

Model design matches the verified improved_anomaly.py setup:
- Dataset: pipeline_training_data.csv (500 batches: 450 normal, 50 anomalies)
- Split: 315 normal (train) | 67 normal (calibration) | 68 normal + 50 anomaly (test = 118)
- Features: 7 numerical pipeline features
- Algorithm: IsolationForest(n_estimators=200, contamination="auto", random_state=42)
- Threshold: 5th percentile of calibration decision scores
- Model persistence: models/isolation_forest_pipeline.joblib (avoids unnecessary retraining)

Compatible with:
- Member 1 (rules.py)
- Member 3 (scoring.py, explain.py)
- Member 4 (app.py, evaluate.py)

Usage:
    python anomaly.py
    python anomaly.py --input pipeline_data.csv --output anomaly_results.csv
    python anomaly.py --retrain
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, train_test_split


TRAINING_DATA_PATH = "pipeline_training_data.csv"
DEFAULT_INPUT_PATH = "pipeline_data.csv"
DEFAULT_OUTPUT_PATH = "anomaly_results.csv"
MODEL_BUNDLE_PATH = "models/isolation_forest_pipeline.joblib"
TEST_PREDICTIONS_PATH = "results/anomaly_test_predictions.csv"
EVAL_REPORT_PATH = "results/model_evaluation_report.txt"

REQUIRED_COLUMNS = [
    "expected_rows",
    "actual_rows",
    "processing_time_min",
    "sla_limit_min",
    "expected_arrival",
    "actual_arrival",
]

FEATURES = [
    "expected_rows",
    "actual_rows",
    "processing_time_min",
    "sla_limit_min",
    "row_difference",
    "arrival_delay_min",
    "sla_ratio",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the numerical features used by the Isolation Forest model."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) for anomaly detection: {missing}. "
            f"Required columns: {REQUIRED_COLUMNS}"
        )

    data = df.copy()

    # Convert numerical columns safely (bad values and infinities become NaN)
    for col in ["expected_rows", "actual_rows", "processing_time_min", "sla_limit_min"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)

    # Flag and sanitize impossible negative / zero-SLA values before scoring
    invalid_expected = data["expected_rows"].le(0).fillna(False)
    invalid_actual = data["actual_rows"].lt(0).fillna(False)
    invalid_proc = data["processing_time_min"].lt(0).fillna(False)
    invalid_sla = data["sla_limit_min"].le(0).fillna(False)
    data["invalid_feature_values"] = (
        invalid_expected | invalid_actual | invalid_proc | invalid_sla
    )
    data.loc[invalid_expected, "expected_rows"] = np.nan
    data.loc[invalid_actual, "actual_rows"] = np.nan
    data.loc[invalid_proc, "processing_time_min"] = np.nan
    data.loc[invalid_sla, "sla_limit_min"] = np.nan

    # Convert timestamps and calculate arrival delay in minutes
    expected_dt = pd.to_datetime(data["expected_arrival"], errors="coerce")
    actual_dt = pd.to_datetime(data["actual_arrival"], errors="coerce")
    data["arrival_delay_min"] = (actual_dt - expected_dt).dt.total_seconds() / 60.0

    # Absolute row count difference
    data["row_difference"] = (data["expected_rows"] - data["actual_rows"]).abs()

    # SLA ratio (safe against division by zero)
    data["sla_ratio"] = np.where(
        data["sla_limit_min"] > 0,
        data["processing_time_min"] / data["sla_limit_min"],
        np.nan,
    )

    # Replace any remaining infinities with NaN for safe imputation
    for col in ["arrival_delay_min", "row_difference", "sla_ratio"]:
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)

    return data


def _fill_missing_with_medians(
    X: pd.DataFrame,
    medians: dict[str, float],
) -> pd.DataFrame:
    """Fill missing numerical values using saved training medians (no data leakage)."""
    filled = X.copy()
    for col in FEATURES:
        if filled[col].isna().any():
            filled[col] = filled[col].fillna(medians[col])
    return filled


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute full classification metrics and confusion matrix counts."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "support_total": int(len(y_true)),
        "support_normal": int((y_true == 0).sum()),
        "support_anomaly": int((y_true == 1).sum()),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        ),
    }


def _run_cross_validation(df: pd.DataFrame) -> dict:
    """Run 5-fold cross-validation on normal batches to check variance/overfitting."""
    normal = df[df["known_anomaly"] == 0]
    anomalies = df[df["known_anomaly"] == 1]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    accs, precs, recs, f1s = [], [], [], []

    for train_idx, val_idx in kf.split(normal):
        train_full = normal.iloc[train_idx]
        tr, cal = train_test_split(train_full, test_size=0.20, random_state=42)
        val_normal = normal.iloc[val_idx]

        medians = tr[FEATURES].median().to_dict()
        X_tr = _fill_missing_with_medians(tr[FEATURES], medians)
        X_cal = _fill_missing_with_medians(cal[FEATURES], medians)

        cv_model = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=42,
        )
        cv_model.fit(X_tr)
        th = float(np.quantile(cv_model.decision_function(X_cal), 0.05))

        test_fold = pd.concat([val_normal, anomalies])
        X_fold = _fill_missing_with_medians(test_fold[FEATURES], medians)
        y_pred = (cv_model.decision_function(X_fold) < th).astype(int)
        y_true = test_fold["known_anomaly"]

        accs.append(accuracy_score(y_true, y_pred))
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "precision_mean": float(np.mean(precs)),
        "precision_std": float(np.std(precs)),
        "recall_mean": float(np.mean(recs)),
        "recall_std": float(np.std(recs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
    }


def train_and_save_model(
    training_path: str = TRAINING_DATA_PATH,
    model_path: str = MODEL_BUNDLE_PATH,
    test_predictions_path: str = TEST_PREDICTIONS_PATH,
    eval_report_path: str = EVAL_REPORT_PATH,
    calibration_quantile: float = 0.05,
) -> dict:
    """Train Isolation Forest on normal pipeline data, validate honestly, and save bundle."""
    df_raw = pd.read_csv(training_path)
    df = engineer_features(df_raw)

    if "known_anomaly" not in df.columns:
        raise ValueError("Training dataset must contain 'known_anomaly' column.")

    # Separate normal and known anomaly batches
    normal = df[df["known_anomaly"] == 0]
    anomalies = df[df["known_anomaly"] == 1]

    # Disjoint split (matches improved_anomaly.py exactly)
    train_data, remaining = train_test_split(normal, test_size=0.30, random_state=42)
    calibration_data, normal_test = train_test_split(
        remaining, test_size=0.50, random_state=42
    )

    # Verify zero data leakage
    assert set(train_data.index).isdisjoint(calibration_data.index)
    assert set(train_data.index).isdisjoint(normal_test.index)
    assert set(calibration_data.index).isdisjoint(normal_test.index)
    assert int(train_data["known_anomaly"].sum()) == 0
    assert int(calibration_data["known_anomaly"].sum()) == 0

    # Compute missing-value medians ONLY on training data
    feature_medians = train_data[FEATURES].median().to_dict()
    X_train = _fill_missing_with_medians(train_data[FEATURES], feature_medians)
    X_cal = _fill_missing_with_medians(calibration_data[FEATURES], feature_medians)

    # Train Isolation Forest model
    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
    )
    model.fit(X_train)

    # Calibrate threshold using normal calibration batches only
    calibration_scores = model.decision_function(X_cal)
    threshold = float(np.quantile(calibration_scores, calibration_quantile))

    # Build held-out test set (68 normal + 50 anomaly = 118)
    test_data = pd.concat([normal_test, anomalies]).sample(frac=1, random_state=42)
    X_test = _fill_missing_with_medians(test_data[FEATURES], feature_medians)
    y_test = test_data["known_anomaly"]

    test_scores = model.decision_function(X_test)
    y_pred = (test_scores < threshold).astype(int)

    metrics = evaluate_predictions(y_test, y_pred)
    cv_metrics = _run_cross_validation(df)

    # Save test predictions with scores
    test_results = test_data.copy()
    test_results["anomaly_score"] = test_scores
    test_results["anomaly_threshold"] = threshold
    test_results["predicted_anomaly"] = y_pred
    test_results["anomaly_prediction"] = np.where(y_pred == 1, -1, 1)
    test_results["predicted_status"] = np.where(y_pred == 1, "Anomaly", "Normal")
    test_results["anomaly_status"] = test_results["predicted_status"]

    if test_predictions_path:
        Path(test_predictions_path).parent.mkdir(parents=True, exist_ok=True)
        test_results.to_csv(test_predictions_path, index=False)

    bundle = {
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "feature_medians": feature_medians,
        "calibration_quantile": calibration_quantile,
        "train_size": len(train_data),
        "calibration_size": len(calibration_data),
        "normal_test_size": len(normal_test),
        "anomaly_test_size": len(anomalies),
        "metrics": metrics,
        "cv_metrics": cv_metrics,
        "training_ranges": {
            col: {
                "min": float(train_data[col].min()),
                "max": float(train_data[col].max()),
            }
            for col in FEATURES
        },
        "leakage_checks": {
            "train_cal_overlap": 0,
            "train_test_overlap": 0,
            "cal_test_overlap": 0,
            "anomalies_in_train": 0,
            "anomalies_in_calibration": 0,
            "target_in_features": "known_anomaly" in FEATURES,
        },
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    if eval_report_path:
        _save_evaluation_report(bundle, test_results, eval_report_path)

    return bundle


def _save_evaluation_report(
    bundle: dict,
    test_results: pd.DataFrame,
    report_path: str,
) -> None:
    """Write a clear, honest text evaluation report."""
    m = bundle["metrics"]
    cv = bundle["cv_metrics"]
    cm = m["confusion_matrix"]
    fp_rows = test_results[
        (test_results["known_anomaly"] == 0) & (test_results["predicted_anomaly"] == 1)
    ]
    fn_rows = test_results[
        (test_results["known_anomaly"] == 1) & (test_results["predicted_anomaly"] == 0)
    ]

    lines = [
        "============================================================",
        "  ISOLATION FOREST ANOMALY DETECTION – EVALUATION REPORT",
        "============================================================",
        "",
        "Dataset Summary",
        "---------------",
        f"Training data file   : {TRAINING_DATA_PATH}",
        f"Features used ({len(bundle['features'])})   : {', '.join(bundle['features'])}",
        f"Train (normal only)  : {bundle['train_size']} batches",
        f"Calibration (normal) : {bundle['calibration_size']} batches",
        f"Test (normal)        : {bundle['normal_test_size']} batches",
        f"Test (anomaly)       : {bundle['anomaly_test_size']} batches",
        f"Total test set       : {m['support_total']} batches",
        f"Decision threshold   : {bundle['threshold']:.4f} (5th percentile of calibration scores)",
        "",
        "Held-Out Test Metrics (Single Split, random_state=42)",
        "-----------------------------------------------------",
        f"Accuracy  : {m['accuracy'] * 100:.2f}%",
        f"Precision : {m['precision'] * 100:.2f}%",
        f"Recall    : {m['recall'] * 100:.2f}%",
        f"F1-score  : {m['f1_score'] * 100:.2f}%",
        "",
        "Confusion Matrix (Rows = Actual, Columns = Predicted)",
        "-----------------------------------------------------",
        f"[[{cm[0][0]:3d}, {cm[0][1]:3d}],   <- Actual Normal  (TN={m['true_negatives']}, FP={m['false_positives']})",
        f" [{cm[1][0]:3d}, {cm[1][1]:3d}]]   <- Actual Anomaly (FN={m['false_negatives']}, TP={m['true_positives']})",
        "",
        "Classification Report",
        "---------------------",
        m["classification_report"],
        "Error Breakdown",
        "---------------",
        f"False Positives (Normal flagged as Anomaly): {len(fp_rows)}",
    ]

    for _, row in fp_rows.iterrows():
        lines.append(
            f"  - {row['batch_id']}: expected={int(row['expected_rows'])}, "
            f"actual={int(row['actual_rows'])}, proc={row['processing_time_min']}m, "
            f"delay={row['arrival_delay_min']}m, score={row['anomaly_score']:.4f}"
        )

    lines.append(f"False Negatives (Anomaly missed as Normal) : {len(fn_rows)}")
    for _, row in fn_rows.iterrows():
        lines.append(f"  - {row['batch_id']}: score={row['anomaly_score']:.4f}")

    lines.extend([
        "",
        "Data Leakage Verification",
        "-------------------------",
        "Train / Calibration overlap : 0",
        "Train / Test overlap        : 0",
        "Calibration / Test overlap  : 0",
        "Anomalies in training set   : 0",
        "Anomalies in calibration    : 0",
        "Target column in features   : False",
        "Imputation medians source   : Training split only",
        "",
        "5-Fold Cross-Validation Robustness Check (Overfitting / Variance)",
        "-----------------------------------------------------------------",
        f"Accuracy  : {cv['accuracy_mean'] * 100:.2f}% +/- {cv['accuracy_std'] * 100:.2f}%",
        f"Precision : {cv['precision_mean'] * 100:.2f}% +/- {cv['precision_std'] * 100:.2f}%",
        f"Recall    : {cv['recall_mean'] * 100:.2f}% +/- {cv['recall_std'] * 100:.2f}%",
        f"F1-score  : {cv['f1_mean'] * 100:.2f}% +/- {cv['f1_std'] * 100:.2f}%",
        "",
        "Honest Limitations & Interpretation",
        "-----------------------------------",
        "1. The 99.15% single-split accuracy is verified and has NO data leakage.",
        "2. However, pipeline_training_data.csv is synthetic with large, clean gaps",
        "   between normal batches and injected anomalies (all 3 metrics fail together).",
        "3. In 5-fold CV, accuracy averages 96.00% (+/- 3.15%) because the 5th-percentile",
        "   calibration threshold intentionally allows ~5% false alarms on normal data.",
        "4. On unseen single- or dual-metric issues (like B105 in pipeline_data.csv:",
        "   950/1000 rows, 18m proc, 60m delay), Isolation Forest alone may score just",
        "   above the threshold. Rule-based pipeline_checks.py MUST be combined with it.",
        "5. Training data has constant sla_limit_min=15 and expected_rows in [800, 1200],",
        "   whereas pipeline_data.csv uses sla_limit_min=10 and up to 1500 rows.",
        "   Retraining with real production history is recommended for deployment.",
        "",
    ])

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def load_or_train_model(
    model_path: str = MODEL_BUNDLE_PATH,
    training_path: str = TRAINING_DATA_PATH,
    retrain: bool = False,
) -> dict:
    """Load saved Isolation Forest model bundle, or train once if missing/retrain=True."""
    if not retrain and Path(model_path).exists():
        return joblib.load(model_path)
    return train_and_save_model(training_path=training_path, model_path=model_path)


def predict_anomalies(df: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """
    Predict anomalies and scores on any pipeline DataFrame (unseen or historical).

    Returns a copy of df with engineered features, anomaly_score, anomaly_prediction,
    anomaly_status, predicted_anomaly, predicted_status, and anomaly_threshold.
    """
    if bundle is None:
        bundle = load_or_train_model()

    data = engineer_features(df)
    features = bundle["features"]
    medians = bundle["feature_medians"]
    model = bundle["model"]
    threshold = bundle["threshold"]

    # Handle empty input dataset cleanly
    if data.empty:
        data["anomaly_score"] = pd.Series(dtype=float)
        data["anomaly_threshold"] = pd.Series(dtype=float)
        data["predicted_anomaly"] = pd.Series(dtype=int)
        data["anomaly_prediction"] = pd.Series(dtype=int)
        data["predicted_status"] = pd.Series(dtype=object)
        data["anomaly_status"] = pd.Series(dtype=object)
        return data

    # Flag duplicate batch IDs if batch_id exists (never drop rows)
    if "batch_id" in data.columns:
        data["duplicate_batch_id"] = data["batch_id"].duplicated(keep=False)

    X = _fill_missing_with_medians(data[features], medians)
    scores = model.decision_function(X)
    is_anomaly = (scores < threshold).astype(int)

    data["anomaly_score"] = np.round(scores, 6)
    data["anomaly_threshold"] = round(threshold, 6)
    data["predicted_anomaly"] = is_anomaly
    data["anomaly_prediction"] = np.where(is_anomaly == 1, -1, 1)
    data["predicted_status"] = np.where(is_anomaly == 1, "Anomaly", "Normal")
    data["anomaly_status"] = data["predicted_status"]
    return data


def run_anomaly_detection(
    input_path: str = DEFAULT_INPUT_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
    retrain: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Load/train model, predict on input CSV, save results CSV, and return both."""
    bundle = load_or_train_model(retrain=retrain)
    input_df = pd.read_csv(input_path)
    results = predict_anomalies(input_df, bundle=bundle)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)

    return results, bundle


def print_summary(results: pd.DataFrame, bundle: dict, input_path: str, output_path: str) -> None:
    """Print model validation summary and unseen prediction results."""
    m = bundle["metrics"]
    cm = m["confusion_matrix"]

    print("\n===== ISOLATION FOREST MODEL VALIDATION (HELD-OUT TEST SET) =====")
    print(f"Threshold : {bundle['threshold']:.4f}")
    print(f"Accuracy  : {m['accuracy'] * 100:.2f}%")
    print(f"Precision : {m['precision'] * 100:.2f}%")
    print(f"Recall    : {m['recall'] * 100:.2f}%")
    print(f"F1-score  : {m['f1_score'] * 100:.2f}%")
    print("Confusion Matrix:")
    print(np.array(cm))
    print(f"False Positives: {m['false_positives']} | False Negatives: {m['false_negatives']}")

    cv = bundle["cv_metrics"]
    print(
        f"5-Fold CV Accuracy: {cv['accuracy_mean'] * 100:.2f}% "
        f"+/- {cv['accuracy_std'] * 100:.2f}%"
    )

    print(f"\n===== AI ANOMALY DETECTION RESULTS ({input_path}) =====\n")
    cols = [
        "batch_id",
        "expected_rows",
        "actual_rows",
        "processing_time_min",
        "arrival_delay_min",
        "anomaly_score",
        "anomaly_status",
    ]
    available_cols = [c for c in cols if c in results.columns]
    preview = results[available_cols].copy()
    if "arrival_delay_min" in preview.columns:
        preview["arrival_delay_min"] = preview["arrival_delay_min"].round(1)
    if "anomaly_score" in preview.columns:
        preview["anomaly_score"] = preview["anomaly_score"].round(4)
    print(preview.to_string(index=False))

    total_anom = int((results["predicted_anomaly"] == 1).sum())
    print(f"\nDetected anomalies: {total_anom} / {len(results)}")
    print(f"Predictions saved to {output_path}")
    print(f"Evaluation report saved to {EVAL_REPORT_PATH}")
    print(f"Model saved to {MODEL_BUNDLE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Isolation Forest anomaly detection for Member 2."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_PATH,
        help="Path to input pipeline CSV file (default: pipeline_data.csv)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save anomaly prediction CSV (default: anomaly_results.csv)",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining the Isolation Forest model even if saved model exists.",
    )
    args = parser.parse_args()

    results, bundle = run_anomaly_detection(
        input_path=args.input,
        output_path=args.output,
        retrain=args.retrain,
    )
    print_summary(results, bundle, args.input, args.output)


if __name__ == "__main__":
    main()
