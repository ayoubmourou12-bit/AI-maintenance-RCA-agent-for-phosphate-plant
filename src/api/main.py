from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src import config
from src.api.schemas import FeedbackRequest, KPIRequest, PredictRequest, RetrieveRequest
from src.services.explain import get_shap_values
from src.services.features import encode_description, enrich_metadata_from_equipment
from src.services.kpis import equipment_kpis, search_equipment
from src.services.loader import append_feedback_to_rag, get_bundle
from src.services.predictor import predict_incident
from src.services.rag import (
    extract_equipment_from_similar,
    get_equipment_candidates,
    retrieve_similar,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_bundle()
    yield


app = FastAPI(
    title="Maintenance AI API",
    version="3.0.0",
    description=(
        "Industrial Maintenance Decision-Support API for Phosphate Processing — "
        "Late-Fusion Hierarchical ML + Hybrid FAISS/TF-IDF RAG + Instant Feedback Learning + Fast SHAP."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _lookup_taxonomy(cause: str, taxonomy_map: dict) -> tuple[str | None, str | None]:
    cleaned = (cause or "").strip()
    if not cleaned:
        return None, None
    entry = taxonomy_map.get(cleaned)
    if not entry:
        low = cleaned.lower()
        for k, v in taxonomy_map.items():
            if k.strip().lower() == low:
                entry = v
                break
    if entry:
        return entry.get("family"), entry.get("mechanism")
    return None, None


@app.get("/health")
def health():
    bundle = get_bundle()
    return {
        "status": "ok",
        "version": app.version,
        "artifact_source": bundle.artifact_source,
        "embedding_model": bundle.embedding_model_name,
        "index_size": int(bundle.faiss_index.ntotal),
        "feedback_indexed_in_rag": int(bundle.feedback_rag_count),
        "hybrid_rag_enabled": bundle.tfidf_vectorizer is not None,
        "models_loaded": ["clf_family", "clf_mechanism", "reg_duration", "clf_severity"],
    }


@app.get("/metadata")
def metadata():
    bundle = get_bundle()
    return {
        "artifact_source": bundle.artifact_source,
        "metadata": bundle.metadata,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    bundle = get_bundle()
    enriched = enrich_metadata_from_equipment(
        bundle,
        equipment=req.equipment,
        equipment_type=req.equipment_type,
        area=req.area,
        department=req.department,
    )
    result = predict_incident(
        bundle,
        description=req.description,
        equipment=enriched["equipment"],
        equipment_type=enriched["equipment_type"],
        area=enriched["area"],
        department=enriched["department"],
        timestamp=req.timestamp,
    )
    result["resolved_metadata"] = enriched
    return result


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    bundle = get_bundle()
    return retrieve_similar(
        bundle,
        req.description,
        top_k=req.top_k,
        equipment_hint=req.equipment,
        area_hint=req.area,
        exclude_planned=req.exclude_planned,
    )


@app.post("/kpis")
def kpis(req: KPIRequest):
    bundle = get_bundle()
    result = equipment_kpis(bundle, req.equipment_name)
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=result.get("error", "Equipment not found"))
    return result


@app.post("/shap")
def shap_explain(req: PredictRequest):
    bundle = get_bundle()
    enriched = enrich_metadata_from_equipment(
        bundle,
        equipment=req.equipment,
        equipment_type=req.equipment_type,
        area=req.area,
        department=req.department,
    )
    return get_shap_values(
        bundle,
        description=req.description,
        equipment=enriched["equipment"],
        equipment_type=enriched["equipment_type"],
        area=enriched["area"],
        department=enriched["department"],
        timestamp=req.timestamp,
    )


@app.post("/full-report")
def full_report(req: PredictRequest):
    bundle = get_bundle()

    q_vec = encode_description(bundle, req.description, is_query=True)

    similar = retrieve_similar(
        bundle,
        req.description,
        top_k=5,
        q_vec=q_vec,
        equipment_hint=req.equipment,
        area_hint=req.area,
        exclude_planned=True,
    )
    resolved_equipment = extract_equipment_from_similar(
        bundle, similar, equipment_hint=req.equipment
    )
    candidates = get_equipment_candidates(similar)

    enriched = enrich_metadata_from_equipment(
        bundle,
        equipment=resolved_equipment or req.equipment,
        equipment_type=req.equipment_type,
        area=req.area,
        department=req.department,
    )

    full_pred = predict_incident(
        bundle,
        description=req.description,
        equipment=enriched["equipment"],
        equipment_type=enriched["equipment_type"],
        area=enriched["area"],
        department=enriched["department"],
        timestamp=req.timestamp,
        similar_cases=similar,
        q_vec=q_vec,
    )

    # Slim non-duplicated prediction block (hierarchical & ml_rag_conflict live once at top level)
    slim_prediction = {
        "duration_hr": full_pred["duration_hr"],
        "severity": full_pred["severity"],
        "severity_proba": full_pred["severity_proba"],
        "high_threshold_applied": full_pred["high_threshold_applied"],
        "confidence": full_pred["confidence"],
        "warning": full_pred["warning"],
    }

    if resolved_equipment:
        kpi = equipment_kpis(bundle, resolved_equipment)
    else:
        kpi = {"found": False, "info": "No equipment name provided or resolved from similar cases"}

    shap_data = (
        get_shap_values(
            bundle,
            description=req.description,
            equipment=enriched["equipment"],
            equipment_type=enriched["equipment_type"],
            area=enriched["area"],
            department=enriched["department"],
            timestamp=req.timestamp,
            q_vec=q_vec,
        )
        if req.include_shap
        else None
    )

    return {
        "prediction": slim_prediction,
        "hierarchical": full_pred["hierarchical"],
        "ml_rag_conflict": full_pred["ml_rag_conflict"],
        "similar_cases": similar,
        "kpis": kpi,
        "shap": shap_data,
        "resolved_equipment": resolved_equipment,
        "resolved_metadata": enriched,
        "equipment_candidates": candidates,
    }


@app.get("/equipment/search")
def equipment_search(q: str = "", limit: int = 10):
    bundle = get_bundle()
    return search_equipment(bundle, query=q, limit=limit)


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    bundle = get_bundle()
    tax_fam, tax_mech = _lookup_taxonomy(req.confirmed_cause, bundle.taxonomy_map)
    confirmed_family = req.confirmed_family or tax_fam
    confirmed_mechanism = req.confirmed_mechanism or tax_mech

    is_correction = False
    if req.predicted_family and confirmed_family:
        is_correction = req.predicted_family != confirmed_family
    elif req.predicted_cause:
        is_correction = req.predicted_cause.strip().lower() != req.confirmed_cause.strip().lower()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "description": req.description,
        "equipment": req.equipment,
        "area": req.area,
        "predicted_family": req.predicted_family,
        "predicted_mechanism": req.predicted_mechanism,
        "predicted_cause": req.predicted_cause,
        "confirmed_cause": req.confirmed_cause,
        "confirmed_family": confirmed_family,
        "confirmed_mechanism": confirmed_mechanism,
        "confirmed_duration": req.confirmed_duration_hr,
        "confirmed_severity": req.confirmed_severity,
        "rca_summary": req.rca_summary,
        "is_correction": is_correction,
        "source": req.source,
    }

    config.FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Instant zero-wait RAG learning: index confirmed fix right away
    indexed_immediately = append_feedback_to_rag(bundle, record)

    with open(config.FEEDBACK_FILE, "r", encoding="utf-8") as f:
        total = sum(1 for line in f if line.strip())

    return {
        "status": "recorded",
        "confirmed_family": confirmed_family,
        "confirmed_mechanism": confirmed_mechanism,
        "is_correction": is_correction,
        "indexed_in_rag": indexed_immediately,
        "total_feedback": total,
    }
