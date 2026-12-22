"""
ClaimLens - synthetic data generator
Creates 4 CSV files with realistic claims/authorization data and planted errors.
Run:  python generate_data.py
"""
import numpy as np, pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(42)
OUT = "."
START = datetime(2026, 9, 1)
DAYS = 60
N_MEMBERS, N_PROVIDERS = 800, 40
SLA_DAYS = 5                      # claims should be processed within 5 days

# ---------- reference: procedures (CPT-style) ----------
proc = pd.DataFrame([
    # code, description, requires_auth, min, max
    ("99213", "Office visit",            False,    800,   2500),
    ("99214", "Office visit (complex)",  False,   1500,   4000),
    ("80053", "Blood test panel",        False,    300,   1200),
    ("71046", "Chest X-ray",             False,    500,   2000),
    ("93000", "ECG",                     False,    400,   1500),
    ("70553", "MRI brain",               True,   8000,  25000),
    ("72148", "MRI spine",               True,   8000,  22000),
    ("74177", "CT abdomen",              True,   6000,  18000),
    ("27447", "Knee replacement",        True,  90000, 250000),
    ("47562", "Gallbladder surgery",     True,  50000, 140000),
    ("66984", "Cataract surgery",        True,  25000,  70000),
    ("59510", "Caesarean delivery",      True,  40000, 120000),
], columns=["procedure_code","description","requires_auth","typical_min","typical_max"])
proc.to_csv(f"{OUT}/procedure_reference.csv", index=False)

icd_pool = ["I10","E11.9","J45.909","M54.5","K80.20","H25.9","N40.1","O80","S83.5","R51.9","G43.909","M17.11"]
members   = [f"MEM{i:05d}" for i in range(1, N_MEMBERS+1)]
providers = [f"PRV{i:03d}" for i in range(1, N_PROVIDERS+1)]
BAD_PROVIDER, BAD_WINDOW = "PRV012", range(40, 46)   # root-cause story

def rand_day(lo, hi): return START + timedelta(days=int(rng.integers(lo, hi)))

# ---------- authorizations ----------
auth_rows = []
auth_procs = proc[proc.requires_auth].procedure_code.tolist()
for i in range(1, 1501):
    sub = rand_day(-20, DAYS-5)
    dec = sub + timedelta(days=int(rng.integers(1, 5)))
    frm = dec + timedelta(days=int(rng.integers(0, 5)))
    to  = frm + timedelta(days=int(rng.choice([14, 30, 45])))
    status = rng.choice(["Approved","Denied","Pending"], p=[0.88, 0.08, 0.04])
    auth_rows.append(dict(
        auth_id=f"AUTH{i:06d}", member_id=rng.choice(members), provider_id=rng.choice(providers),
        procedure_code=rng.choice(auth_procs), submitted_date=sub.date(),
        decision_date=dec.date() if status != "Pending" else None,
        approved_from=frm.date(), approved_to=to.date(), status=status))
auth = pd.DataFrame(auth_rows)

# ---------- claims ----------
claims = []
approved = auth[auth.status == "Approved"].reset_index(drop=True)
cid = 1
for day in range(DAYS):
    n = int(rng.poisson(95))
    for _ in range(n):
        recv = START + timedelta(days=day)
        if rng.random() < 0.30 and len(approved):            # authorized procedure
            a = approved.iloc[int(rng.integers(len(approved)))]
            code = a.procedure_code
            svc  = pd.Timestamp(a.approved_from) + timedelta(days=int(rng.integers(0, (pd.Timestamp(a.approved_to)-pd.Timestamp(a.approved_from)).days + 1)))
            svc  = min(svc.to_pydatetime(), recv)             # service not in the future
            if svc < pd.Timestamp(a.approved_from).to_pydatetime():
                svc = pd.Timestamp(a.approved_from).to_pydatetime()
            mem, prv, aid = a.member_id, a.provider_id, a.auth_id
        else:                                                  # routine procedure, no auth needed
            code = rng.choice(proc[~proc.requires_auth].procedure_code)
            svc  = recv - timedelta(days=int(rng.integers(0, 10)))
            mem, prv, aid = rng.choice(members), rng.choice(providers), None
        p = proc[proc.procedure_code == code].iloc[0]
        amt = round(float(rng.uniform(p.typical_min, p.typical_max)), 2)
        proc_days = int(rng.integers(1, 5))
        processed = recv + timedelta(days=proc_days)
        status = rng.choice(["Paid","Denied"], p=[0.9, 0.1])
        # some recent claims still pending (normal), a few old ones stuck (SLA risk)
        if (DAYS - day) <= 3 and rng.random() < 0.6: status, processed = "Pending", None
        elif rng.random() < 0.012:                    status, processed = "Pending", None   # stuck
        claims.append(dict(
            claim_id=f"CLM{cid:07d}", member_id=mem, provider_id=prv, procedure_code=code,
            diagnosis_code=rng.choice(icd_pool), service_date=svc.date(), billed_amount=amt,
            auth_id=aid, claim_status=status, received_date=recv.date(),
            processed_date=processed.date() if processed else None,
            batch_id=f"BATCH_{recv:%Y%m%d}", is_error=0, error_type=""))
        cid += 1
claims = pd.DataFrame(claims)

# ---------- inject errors ----------
def mark(idx, etype):
    claims.loc[idx, ["is_error","error_type"]] = [1, etype]

clean = claims.index[claims.is_error == 0].to_numpy()
def pick(k):
    global clean
    k = min(k, len(clean)); ch = rng.choice(clean, k, replace=False)
    clean = np.setdiff1d(clean, ch); return ch

# 1 missing required fields
for col in ["member_id","diagnosis_code","service_date"]:
    for i in pick(60):
        claims.loc[i, col] = None; mark(i, "missing_field")
# 2 invalid codes
for i in pick(70):
    if rng.random() < .5: claims.loc[i,"procedure_code"] = rng.choice(["ABC12","9921","7O553","XXXXX"])
    else:                 claims.loc[i,"diagnosis_code"] = rng.choice(["99.9X","1234","E","Z!!"])
    mark(i, "invalid_code")
# 3 authorization needed but missing
need = claims.index[claims.procedure_code.isin(auth_procs) & claims.auth_id.notna() & (claims.is_error==0)].to_numpy()
for i in rng.choice(need, min(90, len(need)), replace=False):
    claims.loc[i,"auth_id"] = None; mark(i, "no_authorization")
# 4 service date outside authorization window
need = claims.index[claims.auth_id.notna() & (claims.is_error==0)].to_numpy()
for i in rng.choice(need, min(90, len(need)), replace=False):
    claims.loc[i,"service_date"] = (pd.Timestamp(claims.loc[i,"service_date"]) + timedelta(days=int(rng.integers(40, 90)))).date()
    mark(i, "date_outside_auth")
# 5 claim uses a Denied/Pending authorization
bad_auth = auth[auth.status.isin(["Denied","Pending"])].auth_id.tolist()
for i in pick(50):
    claims.loc[i,"procedure_code"] = rng.choice(auth_procs)
    claims.loc[i,"auth_id"] = rng.choice(bad_auth); mark(i, "auth_not_approved")
# 6 procedure on claim differs from procedure on authorization
need = claims.index[claims.auth_id.notna() & (claims.is_error==0)].to_numpy()
for i in rng.choice(need, min(60, len(need)), replace=False):
    cur = claims.loc[i,"procedure_code"]
    claims.loc[i,"procedure_code"] = rng.choice([c for c in auth_procs if c != cur]); mark(i, "procedure_mismatch")
# 7 amount outliers (inflated 3x-8x)
for i in pick(80):
    claims.loc[i,"billed_amount"] = round(claims.loc[i,"billed_amount"] * float(rng.uniform(3, 8)), 2); mark(i, "amount_outlier")
# 8 root-cause story: one provider, one week -> date errors
win = [f"BATCH_{(START+timedelta(days=d)):%Y%m%d}" for d in BAD_WINDOW]
cand = claims.index[claims.batch_id.isin(win) & (claims.is_error==0) & claims.auth_id.isna()].to_numpy()
claims.loc[rng.choice(cand, int(len(cand)*0.25), replace=False), "provider_id"] = BAD_PROVIDER
for i in claims.index[(claims.provider_id == BAD_PROVIDER) & claims.batch_id.isin(
        [f"BATCH_{(START+timedelta(days=d)):%Y%m%d}" for d in BAD_WINDOW]) & (claims.is_error==0)]:
    if rng.random() < .75:
        claims.loc[i,"service_date"] = (pd.Timestamp(claims.loc[i,"received_date"]) + timedelta(days=int(rng.integers(20, 60)))).date()
        mark(i, "provider_date_format_issue")
# 9 duplicates
dup_src = claims.sample(120, random_state=1)
dups = dup_src.copy(); dups["claim_id"] = [f"CLM{cid+i:07d}" for i in range(len(dups))]
dups["is_error"], dups["error_type"] = 1, "duplicate_claim"
claims = pd.concat([claims, dups], ignore_index=True).sort_values("received_date").reset_index(drop=True)

# ---------- pipeline runs ----------
runs = []
counts = claims.groupby("batch_id").size()
late_days  = set(rng.choice(range(DAYS), 4, replace=False))
drop_days  = set(rng.choice(range(DAYS), 3, replace=False))
slow_days  = set(rng.choice(range(DAYS), 4, replace=False))
missing    = set(rng.choice(range(DAYS), 2, replace=False))
for d in range(DAYS):
    day = START + timedelta(days=d); bid = f"BATCH_{day:%Y%m%d}"
    expected_n = int(counts.get(bid, 95))
    exp_arr = day.replace(hour=6)
    atype, arr, n, dur, status = "", exp_arr + timedelta(minutes=int(rng.integers(-20, 25))), expected_n, int(rng.normal(25, 4)), "Success"
    if d in late_days:  atype, arr = "late_arrival", exp_arr + timedelta(hours=int(rng.integers(4, 12)))
    if d in drop_days:  atype, n = "row_count_drop", int(expected_n * rng.uniform(0.35, 0.6))
    if d in slow_days:  atype, dur = "slow_processing", int(rng.integers(90, 180))
    if d in missing:    atype, arr, status = "missing_file", None, "Failed"
    runs.append(dict(batch_id=bid, source="claims_feed", expected_arrival=exp_arr,
        actual_arrival=arr, expected_row_count=expected_n, actual_row_count=0 if status=="Failed" else n,
        processing_minutes=None if status=="Failed" else max(dur, 8), status=status,
        is_anomaly=int(atype != ""), anomaly_type=atype))
runs = pd.DataFrame(runs)

# ---------- save ----------
auth.to_csv(f"{OUT}/authorizations.csv", index=False)
claims.to_csv(f"{OUT}/claims.csv", index=False)
runs.to_csv(f"{OUT}/pipeline_runs.csv", index=False)
print("authorizations :", len(auth))
print("claims         :", len(claims), "| errors:", int(claims.is_error.sum()))
print(claims[claims.is_error==1].error_type.value_counts().to_string())
print("pipeline_runs  :", len(runs), "| anomalies:", int(runs.is_anomaly.sum()))
