"""Record-level data-quality checks for ClaimLens."""

from pathlib import Path
from typing import Dict, Iterable

import pandas as pd


OUTPUT_COLUMNS = [
    "record_id",
    "rule_id",
    "rule_name",
    "severity",
    "provider_id",
    "money_at_risk",
    "reason",
]


def _text(values: pd.Series) -> pd.Series:
    """Convert values to trimmed text so blanks are handled consistently."""
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def _empty(values: pd.Series) -> pd.Series:
    """Treat nulls and text containing only spaces as empty."""
    text = _text(values)
    return text.isna() | text.eq("")


def _rule_rows(
    claims: pd.DataFrame,
    flagged: pd.Series,
    rule_id: str,
    rule_name: str,
    severity: str,
    reason: pd.Series,
) -> pd.DataFrame:
    """Build the same seven-column result for every rule."""
    selected = claims.loc[flagged.fillna(False)]
    if selected.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    return pd.DataFrame(
        {
            "record_id": selected["claim_id"],
            "rule_id": rule_id,
            "rule_name": rule_name,
            "severity": severity,
            "provider_id": selected["provider_id"],
            "money_at_risk": pd.to_numeric(
                selected["billed_amount"], errors="coerce"
            ),
            "reason": reason.loc[selected.index],
        },
        columns=OUTPUT_COLUMNS,
    )


def _auth_field(
    claims: pd.DataFrame, auth: pd.DataFrame, field: str
) -> pd.Series:
    """Look up one authorization value for each claim's authorization ID."""
    auth_ids = _text(auth["auth_id"])
    values = pd.Series(auth[field].to_numpy(), index=auth_ids)
    return _text(claims["auth_id"]).map(values)


def rule_r1_missing_required_field(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag a claim if its member, diagnosis, or service date is blank.
    missing = pd.DataFrame(
        {
            field: _empty(claims[field])
            for field in ("member_id", "diagnosis_code", "service_date")
        },
        index=claims.index,
    )
    flagged = missing.any(axis=1)
    reason = missing.apply(
        lambda row: "Missing required field: "
        + ", ".join(row.index[row].tolist())
        + ".",
        axis=1,
    )
    return _rule_rows(
        claims, flagged, "R1", "Missing required field", "High", reason
    )


def rule_r2_invalid_procedure_code(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # A procedure code must have five digits and exist in the reference list.
    code = _text(claims["procedure_code"])
    known_codes = set(_text(proc["procedure_code"]).dropna())
    flagged = ~code.str.fullmatch(r"\d{5}", na=False) | ~code.isin(known_codes)
    reason = pd.Series(
        "Procedure code is not a valid five-digit code in the reference list.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R2", "Invalid procedure code", "Medium", reason
    )


def rule_r3_invalid_diagnosis_code(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # A diagnosis code starts with a letter and two digits, with an optional suffix.
    diagnosis = _text(claims["diagnosis_code"])
    flagged = ~diagnosis.str.fullmatch(
        r"[A-Za-z]\d{2}(?:\.[A-Za-z0-9]+)?", na=False
    )
    flagged = flagged & ~_empty(claims["diagnosis_code"])
    reason = pd.Series(
        "Diagnosis code does not match the expected ICD-10 style.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R3", "Invalid diagnosis code", "Medium", reason
    )


def rule_r4_authorization_missing(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag claims missing an authorization when the procedure requires one.
    requires_auth = _text(proc["requires_auth"]).str.lower().eq("true")
    auth_required_codes = set(_text(proc.loc[requires_auth, "procedure_code"]))
    flagged = _text(claims["procedure_code"]).isin(auth_required_codes) & _empty(
        claims["auth_id"]
    )
    reason = pd.Series(
        "This procedure requires an authorization, but none was provided.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R4", "Authorization missing", "High", reason
    )


def rule_r5_authorization_not_found(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag a provided authorization ID that does not exist in the authorization file.
    known_auth_ids = set(_text(auth["auth_id"]).dropna())
    auth_id = _text(claims["auth_id"])
    flagged = ~_empty(claims["auth_id"]) & ~auth_id.isin(known_auth_ids)
    reason = pd.Series(
        "The authorization ID was not found in the authorization file.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R5", "Authorization not found", "High", reason
    )


def rule_r6_authorization_not_approved(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag claims linked to an authorization that is denied or still pending.
    status = _auth_field(claims, auth, "status").str.lower()
    flagged = status.isin(("denied", "pending"))
    reason = pd.Series(
        "The linked authorization is denied or still pending.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R6", "Authorization not approved", "High", reason
    )


def rule_r7_service_date_outside_window(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Compare service dates with the linked authorization's approved date window.
    service_date = pd.to_datetime(claims["service_date"], errors="coerce")
    approved_from = pd.to_datetime(
        _auth_field(claims, auth, "approved_from"), errors="coerce"
    )
    approved_to = pd.to_datetime(
        _auth_field(claims, auth, "approved_to"), errors="coerce"
    )
    flagged = service_date.notna() & (
        (approved_from.notna() & service_date.lt(approved_from))
        | (approved_to.notna() & service_date.gt(approved_to))
    )
    reason = pd.Series(
        "Service date is before or after the authorization's approved window.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R7", "Date outside authorization window", "High", reason
    )


def rule_r8_procedure_mismatch(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag a claim when its procedure differs from the linked authorization.
    claim_code = _text(claims["procedure_code"])
    auth_code = _auth_field(claims, auth, "procedure_code")
    flagged = auth_code.notna() & claim_code.ne(auth_code)
    reason = pd.Series(
        "Claim procedure code does not match the authorization procedure.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R8", "Procedure mismatch", "High", reason
    )


def rule_r9_duplicate_claim(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag every copy when all five identifying claim values appear more than once.
    keys = pd.DataFrame(
        {
            "member_id": _text(claims["member_id"]),
            "provider_id": _text(claims["provider_id"]),
            "procedure_code": _text(claims["procedure_code"]),
            "service_date": pd.to_datetime(
                claims["service_date"], errors="coerce"
            ),
            "billed_amount": pd.to_numeric(
                claims["billed_amount"], errors="coerce"
            ),
        },
        index=claims.index,
    )
    complete_key = keys.notna().all(axis=1)
    flagged = complete_key & keys.duplicated(keep=False)
    reason = pd.Series(
        "Another claim has the same member, provider, procedure, date, and amount.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R9", "Duplicate claim", "Medium", reason
    )


def rule_r10_amount_out_of_range(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    # Flag a billed amount that is more than twice the procedure's typical maximum.
    maximums = pd.Series(
        pd.to_numeric(proc["typical_max"], errors="coerce").to_numpy(),
        index=_text(proc["procedure_code"]),
    )
    typical_max = _text(claims["procedure_code"]).map(maximums)
    amount = pd.to_numeric(claims["billed_amount"], errors="coerce")
    flagged = typical_max.notna() & amount.gt(typical_max * 2)
    reason = pd.Series(
        "Billed amount is more than twice the procedure's typical maximum.",
        index=claims.index,
    )
    return _rule_rows(
        claims, flagged, "R10", "Amount out of range", "Medium", reason
    )


RULES = (
    rule_r1_missing_required_field,
    rule_r2_invalid_procedure_code,
    rule_r3_invalid_diagnosis_code,
    rule_r4_authorization_missing,
    rule_r5_authorization_not_found,
    rule_r6_authorization_not_approved,
    rule_r7_service_date_outside_window,
    rule_r8_procedure_mismatch,
    rule_r9_duplicate_claim,
    rule_r10_amount_out_of_range,
)

ANSWER_KEY_LABELS = {
    "R1": ("missing_field",),
    "R2": ("invalid_code",),
    "R3": ("invalid_code",),
    "R4": ("no_authorization",),
    # R5 has no planted label in the supplied answer key.
    "R5": (),
    "R6": ("auth_not_approved",),
    "R7": ("date_outside_auth", "provider_date_format_issue"),
    "R8": ("procedure_mismatch",),
    "R9": ("duplicate_claim",),
    "R10": ("amount_outlier",),
}


def _run_rules(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> Dict[str, pd.DataFrame]:
    return {
        f"R{number}": rule(claims, auth, proc)
        for number, rule in enumerate(RULES, start=1)
    }


def _combine_results(results: Iterable[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in results if not f.empty]
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(frames, ignore_index=True).reindex(columns=OUTPUT_COLUMNS)


def run_all_rules(
    claims: pd.DataFrame, auth: pd.DataFrame, proc: pd.DataFrame
) -> pd.DataFrame:
    """Run every record-level rule and return the combined anomaly table."""
    return _combine_results(_run_rules(claims, auth, proc).values())


def print_answer_key_report(
    claims: pd.DataFrame, results: Dict[str, pd.DataFrame]
) -> None:
    """Compare rule results with planted error labels for testing only."""
    if "error_type" not in claims.columns:
        raise ValueError("The test report requires the claims error_type answer key.")
    if "claim_id" not in claims.columns:
        raise ValueError("The test report requires claims to contain claim_id.")

    labels = claims.set_index("claim_id")["error_type"]
    results = dict(results)
    results["R2/R3"] = pd.concat([results.pop("R2"), results.pop("R3")])
    labels_for = dict(ANSWER_KEY_LABELS, **{"R2/R3": ("invalid_code",)})
    for rule_id, rule_result in results.items():
        planted_labels = labels_for[rule_id]
        planted_ids = set(labels.index[labels.isin(planted_labels)])
        flagged_ids = set(rule_result["record_id"])
        caught = flagged_ids & planted_ids
        missed = planted_ids - flagged_ids
        false_alarms = flagged_ids - planted_ids
        note = " (no answer-key category; unplanted)" if not planted_labels else ""
        print(
            f"{rule_id}{note}: flagged={len(flagged_ids)}, "
            f"actually planted={len(planted_ids)}, correctly caught={len(caught)}, "
            f"missed={len(missed)}, false alarms={len(false_alarms)}"
        )
        if rule_id in ("R7", "R8"):
            print("False alarm labels:")
            print(labels[labels.index.isin(false_alarms)].value_counts(dropna=False))
            print("Missed service dates:")
            print(claims[claims["claim_id"].isin(missed)]["service_date"].head(10))


def _find_input(filename: str) -> Path:
    """Use data/ when populated, or the project root for the supplied layout."""
    candidates = (Path("data") / filename, Path(filename))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename}; checked data/ and the project root."
    )


def main() -> None:
    claims = pd.read_csv(_find_input("claims.csv"), dtype={c: "string" for c in ("claim_id", "member_id", "provider_id", "procedure_code", "auth_id")})
    auth = pd.read_csv(
        _find_input("authorizations.csv"),
        dtype={"auth_id": "string", "procedure_code": "string"},
    )
    proc = pd.read_csv(
        _find_input("procedure_reference.csv"),
        dtype={"procedure_code": "string"},
    )

    results = _run_rules(claims, auth, proc)
    combined = _combine_results(results.values())
    output_path = Path("output") / "anomalies.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    print(f"Saved {len(combined)} flagged rows to {output_path}.")
    print_answer_key_report(claims, results)


if __name__ == "__main__":
    main()
