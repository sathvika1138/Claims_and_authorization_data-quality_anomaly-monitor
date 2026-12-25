

import pandas as pd

# Read combined project results
df = pd.read_csv("combined_results.csv")


def detect_patterns(row):
    patterns = []

    # Row-count drop detection
    row_drop = row["row_drop_percent"]

    if row_drop >= 40:
        patterns.append("Major row-count drop")
    elif row_drop >= 10:
        patterns.append("Row-count drop")

    # Detect meaningful late arrivals (more than 5 minutes)
    if row["arrival_delay_min"] > 5:
        patterns.append("Late file arrival")

    # Detect slow processing
    if row["slow_processing"] == True:
        patterns.append("Slow processing")

    # Detect duplicate batch IDs
    if row["duplicate_batch_id"] == True:
        patterns.append("Duplicate batch ID")

    return patterns


def classify_severity(row, patterns):

    # AI-detected anomalies are High severity
    if row["anomaly_status"] == "Anomaly":
        return "High"

    # Other abnormal patterns are Medium severity
    if patterns:
        return "Medium"

    # No abnormal patterns
    return "Low"


# Generate severity and alerts
results = []

for _, row in df.iterrows():

    patterns = detect_patterns(row)
    severity = classify_severity(row, patterns)

    if severity == "High":
        alert = "Critical anomaly detected: " + (
            ", ".join(patterns) if patterns else "AI anomaly detected"
        )

    elif severity == "Medium":
        alert = "Warning: " + ", ".join(patterns)

    else:
        alert = "No significant abnormal pattern detected"

    results.append({
        "batch_id": row["batch_id"],
        "anomaly_score": row["anomaly_score"],
        "anomaly_status": row["anomaly_status"],
        "abnormal_patterns": ", ".join(patterns) if patterns else "None",
        "severity": severity,
        "alert": alert
    })


# Create final report
output = pd.DataFrame(results)

# Save report
output.to_csv("severity_alerts.csv", index=False)

# Display final report
print("\n===== FINAL ANOMALY SEVERITY REPORT =====")
print(output.to_string(index=False))

print("\nReport saved successfully!")
print("Output: severity_alerts.csv")
