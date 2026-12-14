from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.services.features import encode_description
from src.services.loader import ArtifactBundle


GENERIC_EQUIPMENT_NAMES = {"", "nan", "none", "general", "n/a", "na", "unknown"}
INVALID_CAUSES = {"", "other", "none", "nan", "unknown", "missing"}
PLANNED_CAUSES = {
    "scheduled maintenance",
    "scheduled maintenance overrun",
    "opportune maintenance",
    "new job creation",
    "standby",
}


def _is_planned_shutdown_row(row: pd.Series) -> bool:
    if "Is_Planned_Shutdown" in row.index and pd.notna(row["Is_Planned_Shutdown"]):
        if bool(row["Is_Planned_Shutdown"]):
            return True
    cause = str(row.get("Cause") or "").strip().lower()
    if cause in PLANNED_CAUSES:
        return True
    desc = str(row.get("Description") or "").strip().lower()
    if desc.startswith("planned shutdown") or "arrêt planifié" in desc or "fin production" in desc:
        return True
    eq = str(row.get("Equipement Name") or "").strip().lower()
    dur = row.get("Repair_Time_hr")
    if eq == "general" and pd.notna(dur) and float(dur) > 8.0:
        return True
    return False


def retrieve_similar(
    bundle: ArtifactBundle,
    description: str,
    top_k: int = 5,
    q_vec: np.ndarray | None = None,
    equipment_hint: str = "",
    area_hint: str = "",
    exclude_planned: bool = True,
) -> list[dict[str, Any]]:
    """
    Hybrid semantic + lexical retrieval:
      - Dense FAISS cosine search (over-fetches to allow planned-shutdown filtering)
      - TF-IDF lexical cosine similarity (captures exact plant tags: EX1, RP120, CT2', XV8355, PB02)
      - Optional equipment/area context boost + verified-feedback boost
    """
    ntotal = int(bundle.faiss_index.ntotal)
    if ntotal == 0:
        return []

    emb = q_vec if q_vec is not None else encode_description(bundle, description, is_query=True)
    fetch_k = min(ntotal, max(top_k * 6, 30))
    dense_scores, dense_indices = bundle.faiss_index.search(emb, fetch_k)

    candidate_dense: dict[int, float] = {}
    for s, idx in zip(dense_scores[0], dense_indices[0]):
        i = int(idx)
        if 0 <= i < len(bundle.df_ml):
            candidate_dense[i] = float(s)

    # Lexical TF-IDF search to rescue exact equipment/tag matches missed by dense embeddings
    candidate_lex: dict[int, float] = {}
    if bundle.tfidf_vectorizer is not None and bundle.tfidf_matrix is not None:
        lex_query = " ".join(p for p in (description, equipment_hint, area_hint) if p).strip()
        if lex_query:
            q_tfidf = bundle.tfidf_vectorizer.transform([lex_query])
            lex_all = np.asarray((bundle.tfidf_matrix @ q_tfidf.T).toarray()).ravel()
            if lex_all.size > 0:
                top_lex_idxs = np.argsort(-lex_all)[:fetch_k]
                for idx in top_lex_idxs:
                    val = float(lex_all[int(idx)])
                    if val > 0.0:
                        candidate_lex[int(idx)] = val
                for idx in list(candidate_dense.keys()):
                    if idx < lex_all.size:
                        candidate_lex[idx] = float(lex_all[idx])

    all_candidates = set(candidate_dense.keys()) | set(candidate_lex.keys())
    if not all_candidates:
        return []

    eq_hint_low = (equipment_hint or "").strip().lower()
    area_hint_low = (area_hint or "").strip().lower()

    scored_rows: list[tuple[float, float, float, int]] = []
    for idx in all_candidates:
        row = bundle.df_ml.iloc[idx]
        if exclude_planned and _is_planned_shutdown_row(row):
            continue

        # Never retrieve empty/blank historical descriptions (e.g. null rows matching only on equipment tag)
        raw_desc = row.get("Description")
        if pd.isna(raw_desc) or len(str(raw_desc).strip()) < 5:
            continue

        d_sim = candidate_dense.get(idx, 0.0)
        l_sim = candidate_lex.get(idx, 0.0)

        # If a lexical-only candidate wasn't in top fetch_k of FAISS, compute exact cosine if available
        if d_sim == 0.0 and hasattr(bundle.faiss_index, "reconstruct"):
            try:
                vec = bundle.faiss_index.reconstruct(idx)
                d_sim = float(np.dot(emb[0], vec))
            except Exception:
                d_sim = 0.0

        # Hybrid blend (0.75 dense + 0.25 lexical) + small contextual boosts
        hybrid = 0.75 * d_sim + 0.25 * l_sim

        row_eq = str(row.get("Equipement Name") or "").strip().lower()
        row_area = str(row.get("AREA") or "").strip().lower()
        if eq_hint_low and row_eq and (eq_hint_low in row_eq or row_eq in eq_hint_low):
            hybrid += 0.05
        if area_hint_low and row_area and (area_hint_low in row_area or row_area in area_hint_low):
            hybrid += 0.03
        if "From_Feedback" in row.index and pd.notna(row["From_Feedback"]) and bool(row["From_Feedback"]):
            hybrid += 0.04

        scored_rows.append((min(1.0, hybrid), d_sim, l_sim, idx))

    scored_rows.sort(key=lambda t: t[0], reverse=True)
    top_scored = scored_rows[:top_k]
    if not top_scored:
        return []

    cols = [
        "Description",
        "Cause",
        "Cause_Family",
        "Cause_Mechanism",
        "Action",
        "Repair_Time_hr",
        "Equipement Name",
        "AREA",
        "Departement",
        "From_Feedback",
    ]
    available = [c for c in cols if c in bundle.df_ml.columns]

    clean_records: list[dict[str, Any]] = []
    for hybrid_s, dense_s, lex_s, idx in top_scored:
        row = bundle.df_ml.iloc[idx]
        rec: dict[str, Any] = {}
        for k in available:
            v = row[k]
            if pd.isna(v):
                rec[k] = None
            elif k == "Action":
                s_val = str(v).strip()
                rec[k] = None if s_val.lower() in {"nan", "none", ""} else s_val
            elif k == "Repair_Time_hr":
                rec[k] = round(float(v), 2)
            elif k == "From_Feedback":
                rec[k] = bool(v)
            else:
                rec[k] = v
        rec["similarity"] = round(float(hybrid_s), 4)
        rec["dense_similarity"] = round(float(dense_s), 4)
        rec["lexical_similarity"] = round(float(lex_s), 4)
        clean_records.append(rec)

    return clean_records


def extract_equipment_from_similar(
    bundle: ArtifactBundle,
    similar_cases: list[dict[str, Any]],
    equipment_hint: str = "",
) -> str:
    """Resolve most likely exact equipment name: exact/CI hint match -> similarity-weighted RAG vote."""
    col_eq = "Equipement Name"
    hint = (equipment_hint or "").strip()

    if hint and col_eq in bundle.df_ml.columns:
        exact = bundle.df_ml[bundle.df_ml[col_eq] == hint]
        if not exact.empty:
            return hint
        ci = bundle.df_ml[bundle.df_ml[col_eq].astype(str).str.lower() == hint.lower()]
        if not ci.empty:
            return str(ci[col_eq].iloc[0])

    if not similar_cases:
        return hint

    scores: dict[str, float] = defaultdict(float)
    for case in similar_cases:
        eq = str(case.get("Equipement Name") or "").strip()
        sim = float(case.get("similarity") or 0.0)
        if eq.lower() in GENERIC_EQUIPMENT_NAMES:
            continue
        scores[eq] += sim

    if not scores:
        return hint
    return max(scores, key=scores.get)


def get_equipment_candidates(similar_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scores: dict[str, dict[str, float | int]] = defaultdict(lambda: {"score": 0.0, "count": 0})
    for case in similar_cases:
        eq = str(case.get("Equipement Name") or "").strip()
        sim = float(case.get("similarity") or 0.0)
        if eq.lower() in GENERIC_EQUIPMENT_NAMES:
            continue
        scores[eq]["score"] = float(scores[eq]["score"]) + sim
        scores[eq]["count"] = int(scores[eq]["count"]) + 1

    candidates = [
        {
            "equipment": eq,
            "score": round(float(d["score"]), 3),
            "count": int(d["count"]),
            "avg_sim": round(float(d["score"]) / int(d["count"]), 3),
        }
        for eq, d in scores.items()
    ]
    return sorted(candidates, key=lambda x: x["score"], reverse=True)


def infer_specific_cause_from_rag(
    similar_cases: list[dict[str, Any]],
    min_similarity: float = config.DEFAULT_RAG_MIN_SIMILARITY,
    min_agreement: int = config.DEFAULT_RAG_MIN_AGREEMENT,
) -> dict[str, Any]:
    candidates = [
        str(c["Cause"]).strip()
        for c in similar_cases
        if float(c.get("similarity") or 0.0) >= min_similarity
        and c.get("Cause")
        and str(c["Cause"]).strip().lower() not in INVALID_CAUSES
    ]
    if not candidates:
        return {
            "specific_cause": None,
            "evidence": "insufficient_similarity",
            "confidence": None,
            "candidates": {},
        }

    counts = Counter(candidates)
    top_cause, top_count = counts.most_common(1)[0]

    if top_count >= min_agreement:
        return {
            "specific_cause": top_cause,
            "evidence": f"{top_count}/{len(candidates)} similar cases agree",
            "confidence": round(top_count / len(candidates), 2),
            "candidates": dict(counts.most_common(3)),
        }
    return {
        "specific_cause": None,
        "evidence": "no_consensus",
        "confidence": None,
        "candidates": dict(counts.most_common(3)),
    }


def _lookup_family_for_cause(cause: str, taxonomy_map: dict[str, dict[str, str]]) -> str | None:
    cleaned = (cause or "").strip()
    if not cleaned or cleaned.lower() in INVALID_CAUSES:
        return None
    entry = taxonomy_map.get(cleaned)
    if entry:
        return entry.get("family")
    cleaned_lower = cleaned.lower()
    for k, v in taxonomy_map.items():
        if k.strip().lower() == cleaned_lower:
            return v.get("family")
    return None


def detect_ml_rag_conflict(
    level_1: dict[str, Any],
    similar_cases: list[dict[str, Any]],
    taxonomy_map: dict[str, dict[str, str]],
    min_similarity: float = 0.45,
) -> dict[str, Any]:
    """Cross-check Level 1 ML Cause Family against the taxonomy families of top RAG cases."""
    ml_family = level_1.get("cause_family")
    all_proba = level_1.get("all_proba") or {}

    rag_families: list[str] = []
    for case in similar_cases:
        if float(case.get("similarity") or 0.0) < min_similarity:
            continue
        fam = case.get("Cause_Family")
        if not fam or str(fam).strip().lower() in INVALID_CAUSES:
            fam = _lookup_family_for_cause(str(case.get("Cause") or ""), taxonomy_map)
        if fam and str(fam).strip().lower() not in INVALID_CAUSES:
            rag_families.append(str(fam).strip())

    if not rag_families:
        return {
            "has_conflict": False,
            "ml_family": ml_family,
            "rag_family": None,
            "rag_family_support": None,
            "message": None,
        }

    counts = Counter(rag_families)
    rag_top_family, rag_top_count = counts.most_common(1)[0]
    support_str = f"{rag_top_count}/{len(rag_families)}"

    if ml_family == "Instrumentation" and rag_top_family == "Process / Material":
        return {
            "has_conflict": True,
            "severity": "warning",
            "ml_family": ml_family,
            "rag_family": rag_top_family,
            "rag_family_support": support_str,
            "message": (
                "ML/RAG divergence: similar historical texts describe a Process / Material "
                f"blockage ({support_str}), but ML classifies this as Instrumentation "
                f"({round(float(all_proba.get('Instrumentation', 0)) * 100, 1)}%). "
                "Verify sensors, level detectors, and interlocks for a possible false trip before clearing."
            ),
        }

    if ml_family != rag_top_family and rag_top_count >= 2:
        return {
            "has_conflict": True,
            "severity": "info",
            "ml_family": ml_family,
            "rag_family": rag_top_family,
            "rag_family_support": support_str,
            "message": (
                f"ML predicts '{ml_family}' while {support_str} similar historical cases "
                f"belong to '{rag_top_family}'. Investigate both hypotheses during inspection."
            ),
        }

    return {
        "has_conflict": False,
        "ml_family": ml_family,
        "rag_family": rag_top_family,
        "rag_family_support": support_str,
        "message": None,
    }
