from __future__ import annotations

from difflib import get_close_matches
from typing import Any

import pandas as pd

from src.services.loader import ArtifactBundle


def equipment_kpis(bundle: ArtifactBundle, equipment_name: str) -> dict[str, Any]:
    """Compute MTTR, MTBF, Availability, and recent causes with 5-level fuzzy equipment matching."""
    query = (equipment_name or "").strip()
    if not query:
        return {"found": False, "error": "No equipment name provided"}

    df_ml = bundle.df_ml
    col_eq = "Equipement Name" if "Equipement Name" in df_ml.columns else df_ml.columns[0]

    # 1. Exact match
    rows = df_ml[df_ml[col_eq] == query]

    # 2. Case-insensitive exact match
    if rows.empty:
        rows = df_ml[df_ml[col_eq].astype(str).str.lower() == query.lower()]

    # 3. Partial contains match
    if rows.empty:
        mask = df_ml[col_eq].astype(str).str.contains(query, case=False, na=False, regex=False)
        rows = df_ml[mask]

    # 4. Reverse contains (DB equipment name appears inside query)
    if rows.empty:
        q_lower = query.lower()
        mask = df_ml[col_eq].apply(
            lambda x: str(x).lower() in q_lower
            if pd.notna(x) and str(x).strip() != ""
            else False
        )
        rows = df_ml[mask]

    # 5. Difflib token similarity fallback
    if rows.empty:
        all_names = df_ml[col_eq].dropna().astype(str).unique().tolist()
        close_matches = get_close_matches(query, all_names, n=3, cutoff=0.50)
        if close_matches:
            rows = df_ml[df_ml[col_eq].isin(close_matches)]
            matched_names = close_matches
        else:
            sample = all_names[:20]
            return {
                "found": False,
                "error": f"Equipment '{query}' not found",
                "available_samples": sample,
                "suggestion": "Use exact name from /equipment/search",
            }
    else:
        matched_names = rows[col_eq].dropna().astype(str).unique().tolist()

    mttr_val = rows["Repair_Time_hr"].mean(skipna=True) if "Repair_Time_hr" in rows.columns else 0.0
    mtbf_val = rows["MTBF_hr"].mean(skipna=True) if "MTBF_hr" in rows.columns else 0.0
    mttr = 0.0 if pd.isna(mttr_val) else float(mttr_val)
    mtbf = 0.0 if pd.isna(mtbf_val) else float(mtbf_val)
    avail = round((mtbf / (mtbf + mttr)) * 100.0, 2) if (mtbf + mttr) > 0 else 0.0

    last_causes = (
        rows["Cause"].dropna().astype(str).tail(5).tolist()
        if "Cause" in rows.columns
        else []
    )

    return {
        "found": True,
        "equipment": query,
        "matched_as": matched_names,
        "failures": int(len(rows)),
        "mttr_hr": round(mttr, 2),
        "mtbf_hr": round(mtbf, 2),
        "availability_pct": avail,
        "last_5_causes": last_causes,
    }


def search_equipment(bundle: ArtifactBundle, query: str = "", limit: int = 10) -> dict[str, Any]:
    col_eq = "Equipement Name"
    df_ml = bundle.df_ml
    if col_eq not in df_ml.columns:
        return {"results": [], "query": query, "total": 0}

    all_names = df_ml[col_eq].dropna().astype(str).unique().tolist()
    q = (query or "").strip()

    if not q:
        top = df_ml[col_eq].dropna().astype(str).value_counts().head(limit).index.tolist()
        return {"results": top, "query": q, "total": len(all_names)}

    matches = [name for name in all_names if q.lower() in name.lower()]
    if len(matches) < 3:
        close = get_close_matches(q, all_names, n=5, cutoff=0.40)
        matches = list(dict.fromkeys(matches + close))

    return {"results": matches[:limit], "query": q, "total": len(matches)}
