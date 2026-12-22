"""
DataGuard AI - Member 4 dashboard
Run from the project root:
    streamlit run app.py

The dashboard accepts a CSV upload or reads a CSV from the data/ folder.
It displays existing validation/anomaly/scoring columns when available.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

from evaluate import evaluate_predictions, find_prediction_column

st.set_page_config(
    page_title="DataGuard AI | Monitoring Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ DataGuard AI")
st.caption("Data quality, pipeline monitoring, anomaly detection and risk overview")

# ---------- Load data ----------
def load_project_csv():
    """Find a likely CSV in common project data folders."""
    root = Path(__file__).resolve().parent
    candidates = []
    for folder_name in ("data", "dataset", "datasets", "outputs", "results"):
        folder = root / folder_name
        if folder.exists():
            candidates.extend(sorted(folder.glob("*.csv")))
    if not candidates:
        return None, None
    # Prefer a file whose name suggests processed/combined results.
    preferred = [
        p for p in candidates
        if any(word in p.name.lower() for word in ("result", "processed", "combined", "output"))
    ]
    selected = preferred[0] if preferred else candidates[0]
    try:
        return pd.read_csv(selected), str(selected)
    except Exception:
        return None, None


uploaded = st.sidebar.file_uploader("Upload transaction/results CSV", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        source_name = uploaded.name
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()
else:
    df, source_name = load_project_csv()
    if df is None:
        st.info("Upload your project CSV using the sidebar. A CSV in data/, dataset/, datasets/, outputs/ or results/ will also be loaded automatically.")
        st.stop()

if df.empty:
    st.warning("The selected CSV has no rows.")
    st.stop()

st.sidebar.success(f"Loaded: {source_name}")
st.sidebar.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")

# ---------- Overview ----------
st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total records", f"{len(df):,}")
c2.metric("Total columns", len(df.columns))
missing_cells = int(df.isna().sum().sum())
c3.metric("Missing cells", f"{missing_cells:,}")
duplicate_rows = int(df.duplicated().sum())
c4.metric("Duplicate rows", f"{duplicate_rows:,}")

with st.expander("Preview data", expanded=True):
    st.dataframe(df.head(100), use_container_width=True)

# ---------- Error / rule analysis ----------
st.subheader("Validation and error analysis")
error_col = "error_type" if "error_type" in df.columns else None

if error_col:
    errors = df[error_col].fillna("No error / blank").astype(str).value_counts()
    st.write("Records grouped by error_type")
    st.bar_chart(errors)
    st.metric("Rows with a labelled error", int(
        df[error_col].notna().sum()
    ))
else:
    st.info("No 'error_type' column found. Add the ground-truth error_type column to the results CSV to show error distribution and run evaluation.")

# Show commonly produced output columns from Members 1-3 if present.
interesting_terms = (
    "error", "rule", "valid", "anomal", "severity", "risk", "amount",
    "provider", "batch", "sla", "late", "duplicate", "reason", "recommend"
)
matching_cols = [col for col in df.columns if any(t in str(col).lower() for t in interesting_terms)]
if matching_cols:
    st.write("Available validation / risk fields")
    st.dataframe(df[matching_cols].head(200), use_container_width=True)

# ---------- Grouping ----------
st.subheader("Provider and batch summary")
provider_col = next((c for c in df.columns if str(c).lower() in ("provider", "provider_id", "provider_name")), None)
batch_col = next((c for c in df.columns if str(c).lower() in ("batch", "batch_id", "batch_name")), None)

if provider_col:
    st.write(f"Records by {provider_col}")
    st.bar_chart(df[provider_col].fillna("Unknown").astype(str).value_counts().head(15))
else:
    st.caption("Provider grouping is unavailable because no provider column was found.")

if batch_col:
    st.write(f"Records by {batch_col}")
    st.bar_chart(df[batch_col].fillna("Unknown").astype(str).value_counts().head(15))
else:
    st.caption("Batch grouping is unavailable because no batch column was found.")

# ---------- Accuracy evaluation ----------
st.subheader("Model / rule accuracy evaluation")
pred_col = find_prediction_column(df.columns)

if error_col and pred_col:
    st.caption(f"Ground truth: error_type | Prediction: {pred_col}")
    metrics, report_df, confusion_df = evaluate_predictions(
        df, actual_col=error_col, predicted_col=pred_col
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    m2.metric("Correct predictions", f"{metrics['correct']:,}")
    m3.metric("Evaluated records", f"{metrics['total']:,}")

    st.write("Per-class evaluation")
    st.dataframe(report_df, use_container_width=True)

    st.write("Confusion matrix")
    st.dataframe(confusion_df, use_container_width=True)

    st.download_button(
        "Download evaluation report",
        report_df.to_csv(index=False).encode("utf-8"),
        file_name="dataguard_evaluation_report.csv",
        mime="text/csv",
    )
else:
    st.info(
        "Accuracy evaluation needs both 'error_type' (actual answer key) and a prediction column. "
        "Accepted prediction names include predicted_error_type, prediction, predicted_label, "
        "detected_error_type and predicted_error."
    )

# ---------- Download ----------
st.subheader("Export")
st.download_button(
    "Download displayed dataset",
    df.to_csv(index=False).encode("utf-8"),
    file_name="dataguard_dashboard_data.csv",
    mime="text/csv",
)
