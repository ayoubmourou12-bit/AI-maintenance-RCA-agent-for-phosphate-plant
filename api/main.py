from fastapi import FastAPI, HTTPException
from api.schemas import PredictRequest, RetrieveRequest, KPIRequest,FeedbackRequest
import api.services as svc
from datetime import datetime
from pathlib import Path
import json

app = FastAPI(title="Maintenance AI API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok", "index_size": svc.index.ntotal}

@app.post("/predict")
def predict(req: PredictRequest):
    return svc.predict_failure(
        req.description, req.equipment,
        req.equipment_type, req.area, req.department
    )

@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    return svc.retrieve_similar(req.description, req.top_k)

@app.post("/kpis")
def kpis(req: KPIRequest):
    result = svc.equipment_kpis(req.equipment_name)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result

@app.post("/shap")
def shap_explain(req: PredictRequest):
    return svc.get_shap_values(
        req.description, req.equipment,
        req.equipment_type, req.area, req.department
    )

@app.post("/full-report")
def full_report(req: PredictRequest):
    prediction = svc.predict_failure(
        req.description, req.equipment,
        req.equipment_type, req.area, req.department
    )
    similar = svc.retrieve_similar(req.description, top_k=5)

    resolved_equipment = svc.extract_equipment_from_similar(
        similar, equipment_hint=req.equipment
    )
    candidates = svc.get_equipment_candidates(similar)

    kpi = {}
    if resolved_equipment:
        kpi = svc.equipment_kpis(resolved_equipment)
        if "error" in kpi:
            kpi = {"info": f"No KPI data for '{resolved_equipment}'"}

    shap = svc.get_shap_values(
        req.description, req.equipment,
        req.equipment_type, req.area, req.department
    )

    # ── Hiérarchique ─────────────────────────────────────────────
    hierarchical = svc.predict_hierarchical(
        req.description, req.equipment,
        req.equipment_type, req.area, req.department,
        similar_cases=similar
    )

    return {
        "prediction":           prediction,
        "hierarchical":         hierarchical,   # ← nouveau
        "similar_cases":        similar,
        "kpis":                 kpi,
        "shap":                 shap,
        "resolved_equipment":   resolved_equipment,
        "equipment_candidates": candidates
    }
@app.get("/equipment/search")
def search_equipment(q: str = "", limit: int = 10):
    """
    Cherche les noms d'équipements dans le DataFrame.
    Utilisé par Streamlit pour l'autocomplete.
    """
    col_eq    = "Equipement Name"
    all_names = df_ml[col_eq].dropna().unique()

    if not q:
        # Retourner les plus fréquents
        top = (df_ml[col_eq]
               .value_counts()
               .head(limit)
               .index.tolist())
        return {"results": top, "query": q}

    # Filtrer par contains insensible à la casse
    matches = [
        name for name in all_names
        if q.lower() in str(name).lower()
    ]

    # Si peu de résultats, ajouter la similarité floue
    if len(matches) < 3:
        from difflib import get_close_matches
        close = get_close_matches(q, all_names, n=5, cutoff=0.40)
        matches = list(dict.fromkeys(matches + close))  # dédupliquer

    return {
        "results": matches[:limit],
        "query":   q,
        "total":   len(matches)
    }
FEEDBACK_FILE = Path("notebooks/models/feedback_log.jsonl")

@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    record = {
        "timestamp":          datetime.now().isoformat(),
        "description":        req.description,
        "equipment":          req.equipment,
        "area":               req.area,
        "predicted_cause":    req.predicted_cause,
        "confirmed_cause":    req.confirmed_cause,
        "confirmed_duration": req.confirmed_duration_hr,
        "confirmed_severity": req.confirmed_severity,
        "rca_summary":        req.rca_summary,
        "is_correction":      req.predicted_cause != req.confirmed_cause
    }

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total = sum(1 for _ in open(FEEDBACK_FILE, encoding="utf-8"))
    return {
        "status":         "recorded",
        "is_correction":  record["is_correction"],
        "total_feedback": total
    }