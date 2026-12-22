"""
DataGuard AI - Member 4 evaluation module

Ground-truth / answer-key column:
    error_type

Prediction column (one of these):
    predicted_error_type, prediction, predicted_label,
    detected_error_type, predicted_error

Run:
    python evaluate.py path/to/results.csv

Optional:
    python evaluate.py path/to/results.csv --prediction-column predicted_error_type
"""

import argparse
from pathlib import Path
import pandas as pd


PREDICTION_CANDIDATES = [
    "predicted_error_type",
    "prediction",
    "predicted_label",
    "detected_error_type",
    "predicted_error",
]


def find_prediction_column(columns):
    """Return the first recognized prediction column, ignoring case."""
    lookup = {str(col).strip().lower(): col for col in columns}
    for candidate in PREDICTION_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]
    return None


def normalize_label(value):
    """Normalize labels so capitalization and surrounding spaces do not affect scoring."""
    if pd.isna(value):
        return "__missing__"
    return str(value).strip().lower()


def evaluate_predictions(data, actual_col="error_type", predicted_col=None):
    """
    Compare predicted labels against the error_type answer key.

    Returns:
        metrics: dictionary containing accuracy and record counts
        report_df: per-class precision, recall and F1
        confusion_df: confusion matrix as a DataFrame
    """
    if actual_col not in data.columns:
        raise ValueError(
            f"Required answer-key column '{actual_col}' was not found. "
            f"Available columns: {list(data.columns)}"
        )

    if predicted_col is None:
        predicted_col = find_prediction_column(data.columns)

    if predicted_col is None or predicted_col not in data.columns:
        raise ValueError(
            "Prediction column not found. Add one of these columns: "
            + ", ".join(PREDICTION_CANDIDATES)
        )

    actual = data[actual_col].map(normalize_label)
    predicted = data[predicted_col].map(normalize_label)

    # Ignore rows where the actual answer key is blank; they cannot be scored.
    valid = actual != "__missing__"
    actual = actual[valid].reset_index(drop=True)
    predicted = predicted[valid].reset_index(drop=True)

    if len(actual) == 0:
        raise ValueError(f"No non-empty values were found in '{actual_col}'.")

    labels = sorted(set(actual) | set(predicted))
    correct = int((actual == predicted).sum())
    total = int(len(actual))
    accuracy = correct / total

    rows = []
    for label in labels:
        true_positive = int(((actual == label) & (predicted == label)).sum())
        false_positive = int(((actual != label) & (predicted == label)).sum())
        false_negative = int(((actual == label) & (predicted != label)).sum())

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        support = int((actual == label).sum())

        rows.append({
            "error_type": label,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        })

    report_df = pd.DataFrame(rows)
    confusion_df = pd.DataFrame(
        0, index=labels, columns=labels, dtype=int
    )
    confusion_df.index.name = "Actual / Predicted"
    for true_label, predicted_label in zip(actual, predicted):
        confusion_df.loc[true_label, predicted_label] += 1

    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "actual_column": actual_col,
        "prediction_column": predicted_col,
    }
    return metrics, report_df, confusion_df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DataGuard AI predictions against the error_type answer key."
    )
    parser.add_argument("csv_file", help="CSV containing error_type and prediction columns")
    parser.add_argument(
        "--prediction-column",
        default=None,
        help="Name of the prediction column (auto-detected if omitted)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        raise SystemExit(f"File not found: {csv_path}")

    data = pd.read_csv(csv_path)
    try:
        metrics, report_df, confusion_df = evaluate_predictions(
            data,
            actual_col="error_type",
            predicted_col=args.prediction_column,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    print("\nDataGuard AI Evaluation")
    print("-----------------------")
    print(f"Answer key column : {metrics['actual_column']}")
    print(f"Prediction column : {metrics['prediction_column']}")
    print(f"Correct predictions: {metrics['correct']} / {metrics['total']}")
    print(f"Accuracy           : {metrics['accuracy']:.2%}")

    print("\nPer-class report")
    print(report_df.to_string(index=False))

    print("\nConfusion matrix")
    print(confusion_df.to_string())

    output_path = csv_path.with_name("evaluation_report.csv")
    report_df.to_csv(output_path, index=False)
    print(f"\nSaved per-class report to: {output_path}")


if __name__ == "__main__":
    main()
