from pathlib import Path

path = Path(__file__).resolve().parent / "data" / "pipeline_runs.csv"
if path.exists():
    raise SystemExit("pipeline_runs.csv already exists, nothing changed")

path.parent.mkdir(exist_ok=True)
path.write_text("""batch_id,source,expected_arrival,actual_arrival,expected_row_count,actual_row_count,processing_minutes
B1,claims,2026-12-01 08:00,2026-12-01 08:05,1000,990,20
B2,claims,2026-12-02 08:00,2026-12-02 09:00,1000,500,25
B3,claims,2026-12-03 08:00,2026-12-03 08:10,1000,995,240
B4,claims,2026-12-04 08:00,,1000,,
""")
print("Created", path)