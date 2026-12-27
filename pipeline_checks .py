"""Late file and SLA deadline checks. Run: python pipeline_checks.py"""
from pathlib import Path

import pandas as pd

# Names used in the code (left) and headers in pipeline_runs.csv (right)
COLUMNS = {
    "run_id": "batch_id",
    "pipeline": "source",
    "expected": "expected_arrival",
    "arrived": "actual_arrival",
    "minutes": "processing_minutes",
}
SLA_HOURS = 4         # ASSUMED: processing must finish this long after expected arrival
LATE_MINUTES = 30     # later than this is a late file
SLA_BUFFER = 30       # warn when this close to the deadline

ROOT = Path(__file__).resolve().parent


def check_pipelines(raw):
    missing = [c for c in COLUMNS.values() if c not in raw.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nYour file has: {list(raw.columns)}")

    df = raw.rename(columns={v: k for k, v in COLUMNS.items()})
    for col in ("expected", "arrived"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

    delay = (df["arrived"] - df["expected"]).dt.total_seconds() / 60
    finish = df["arrived"] + pd.to_timedelta(df["minutes"], unit="m")
    deadline = df["expected"] + pd.Timedelta(hours=SLA_HOURS)
    spare = (deadline - finish).dt.total_seconds() / 60
    overdue = df["arrived"].isna() & (deadline < pd.Timestamp.now())

    checks = [
        ("Late file", "Medium", delay > LATE_MINUTES,
         "Delay at the source or in transfer", "Contact the sender and check the transfer job"),
        ("File not received", "High", df["arrived"].isna(),
         "File was not sent or transfer failed", "Request the file again"),
        ("SLA breached", "High", (spare < 0) | overdue,
         "File missing, late or slow to process", "Escalate and inform downstream teams"),
        ("SLA at risk", "Medium", (spare >= 0) & (spare < SLA_BUFFER),
         "Very little time left before the deadline", "Prioritise and monitor this pipeline"),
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
    alerts = check_pipelines(pd.read_csv(path))
    (ROOT / "output").mkdir(exist_ok=True)
    alerts.to_csv(ROOT / "output" / "pipeline_alerts.csv", index=False)
    print(f"Saved {len(alerts)} pipeline alerts to output/pipeline_alerts.csv")
    print(alerts["issue"].value_counts().to_string())
