"""Row-drop and slow-processing checks. Run: python row_speed_checks.py"""
from pathlib import Path

import pandas as pd

# Names used in the code (left) and headers in pipeline_runs.csv (right)
COLUMNS = {
    "run_id": "batch_id",
    "pipeline": "source",
    "expected_rows": "expected_row_count",
    "rows": "actual_row_count",
    "minutes": "processing_minutes",
}
ROW_DROP = 0.70       # below 70% of the expected row count
SLOW = 1.5            # more than 1.5 times the usual (median) duration

ROOT = Path(__file__).resolve().parent


def check_rows_and_speed(raw):
    missing = [c for c in COLUMNS.values() if c not in raw.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nYour file has: {list(raw.columns)}")

    df = raw.rename(columns={v: k for k, v in COLUMNS.items()})
    for col in ("rows", "expected_rows", "minutes"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    usual = df.groupby("pipeline")["minutes"].transform("median")

    checks = [
        ("Row-count drop", "High", df["rows"] < ROW_DROP * df["expected_rows"],
         "Partial or truncated file", "Compare with the source count and reload"),
        ("Slow processing", "Medium", df["minutes"] > SLOW * usual,
         "Heavy load or a slow processing step", "Check job logs and resources"),
    ]

    found = []
    for issue, severity, mask, cause, fix in checks:
        hit = df.loc[mask, ["run_id", "pipeline"]]
        found.append(hit.assign(issue=issue, severity=severity,
                                likely_cause=cause, recommended_fix=fix))
    return pd.concat(found, ignore_index=True)


if __name__ == "__main__":
    path = ROOT / "data" / "pipeline_runs.csv"
    if not path.exists():
        path = ROOT / "pipeline_runs.csv"
    alerts = check_rows_and_speed(pd.read_csv(path))
    (ROOT / "output").mkdir(exist_ok=True)
    alerts.to_csv(ROOT / "output" / "row_speed_alerts.csv", index=False)
    print(f"Saved {len(alerts)} alerts to output/row_speed_alerts.csv")
    print(alerts["issue"].value_counts().to_string())