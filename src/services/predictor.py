from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from src import config
from src.services.features import build_feature_vector, encode_description
from src.services.loader import ArtifactBundle
from src.services.rag import detect_ml_rag_conflict, infer_specific_cause_from_rag


def apply_family_margin(
    proba_row: np.ndarray,
    class_names: list[str],
    boost_class: str = config.DEFAULT_FAMILY_BOOST_CLASS,
    base_class: str = config.DEFAULT_FAMILY_BASE_CLASS,
    margin: float = config.DEFAULT_FAMILY_MARGIN,
) -> tuple[str, float, bool]:
    """
    Apply calibrated margin rule: if `boost_class` (Instrumentation) is 2nd
    and within `margin` of `base_class` (Process / Material), switch to `boost_class`.
    """
    order = np.argsort(-proba_row)
    top_idx = int(order[0])
    top_label = class_names[top_idx]

    if margin > 0.0 and len(order) >= 2:
        sec_idx = int(order[1])
        sec_label = class_names[sec_idx]
        if (
            top_label == base_class
            and sec_label == boost_class
            and float(proba_row[top_idx] - proba_row[sec_idx]) < margin
        ):
            return sec_label, float(proba_row[sec_idx]), True

    return top_label, float(proba_row[top_idx]), False


def apply_severity_threshold(
    proba_row: np.ndarray,
    class_names: list[str],
    high_threshold: float = config.DEFAULT_SEVERITY_HIGH_THRESHOLD,
) -> tuple[str, bool]:
    """Promote prediction to 'High' whenever P(High) >= high_threshold."""
    if "High" in class_names:
        high_idx = class_names.index("High")
        if float(proba_row[high_idx]) >= high_threshold:
            argmax_label = class_names[int(np.argmax(proba_row))]
            return "High", (argmax_label != "High")
    return class_names[int(np.argmax(proba_row))], False


def mask_mechanisms_for_family(
    proba_row: np.ndarray,
    mech_labels: list[str],
    predicted_family: str,
    family_to_mechanisms: dict[str, list[str]],
) -> tuple[str, float, dict[str, float], bool]:
    """
    Enforce hierarchical consistency (Level 1 -> Level 2): restrict mechanism choice
    to mechanisms valid for `predicted_family` per config/taxonomy.json and renormalize.
    """
    allowed = set(family_to_mechanisms.get(predicted_family, []))
    valid_idxs = [i for i, name in enumerate(mech_labels) if name in allowed]

    if not valid_idxs:
        top_idx = int(np.argmax(proba_row))
        all_p = {lbl: round(float(p), 3) for lbl, p in zip(mech_labels, proba_row)}
        return mech_labels[top_idx], float(proba_row[top_idx]), all_p, False

    raw_top_idx = int(np.argmax(proba_row))
    masked_vals = np.array([float(proba_row[i]) for i in valid_idxs], dtype=np.float64)
    total = float(masked_vals.sum())
    if total > 0.0:
        norm_vals = masked_vals / total
    else:
        norm_vals = np.full(len(valid_idxs), 1.0 / len(valid_idxs))

    best_local = int(np.argmax(norm_vals))
    best_global_idx = valid_idxs[best_local]
    best_label = mech_labels[best_global_idx]
    best_conf = float(norm_vals[best_local])

    masked_proba_dict = {
        mech_labels[i]: round(float(norm_vals[k]), 3)
        for k, i in enumerate(valid_idxs)
    }
    was_changed = best_global_idx != raw_top_idx
    return best_label, best_conf, masked_proba_dict, was_changed


def _aligned_proba_dict(model: Any, encoder: Any, proba_row: np.ndarray) -> tuple[list[str], dict[str, float]]:
    if hasattr(model, "classes_"):
        labels = [str(c) for c in encoder.inverse_transform(model.classes_)]
    else:
        labels = [str(c) for c in encoder.classes_]
    proba_dict = {lbl: round(float(p), 3) for lbl, p in zip(labels, proba_row)}
    return labels, proba_dict


def predict_incident(
    bundle: ArtifactBundle,
    description: str,
    equipment: str = "",
    equipment_type: str = "",
    area: str = "",
    department: str = "",
    timestamp: datetime | None = None,
    similar_cases: list[dict[str, Any]] | None = None,
    q_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Unified hierarchical Late Fusion prediction pipeline:
      - Level 1: Cause Family (LateFusionClassifier + Instrumentation margin rule)
      - Level 2: Failure Mechanism (LateFusionClassifier + L1->L2 taxonomy masking)
      - Level 3: Specific Root Cause (Hybrid RAG consensus)
      - Repair Duration (LateFusionDurationRegressor, log1p unplanned breakdowns)
      - Severity (LateFusionClassifier + High-recall threshold rule)
      - ML vs. RAG Cross-Check
    """
    emb = q_vec if q_vec is not None else encode_description(bundle, description, is_query=True)

    x_family = build_feature_vector(
        bundle, description, equipment, equipment_type, area, department,
        n_struct=bundle.n_struct_for(bundle.clf_family), timestamp=timestamp, q_vec=emb,
    )
    x_mech = build_feature_vector(
        bundle, description, equipment, equipment_type, area, department,
        n_struct=bundle.n_struct_for(bundle.clf_mechanism), timestamp=timestamp, q_vec=emb,
    )
    x_dur = build_feature_vector(
        bundle, description, equipment, equipment_type, area, department,
        n_struct=bundle.n_struct_for(bundle.reg_duration), timestamp=timestamp, q_vec=emb,
    )
    x_sev = build_feature_vector(
        bundle, description, equipment, equipment_type, area, department,
        n_struct=bundle.n_struct_for(bundle.clf_severity), timestamp=timestamp, q_vec=emb,
    )

    # ── Level 1: Cause Family ──────────────────────────────────────────
    fam_meta = bundle.metadata.get("family", {})
    margin = float(fam_meta.get("threshold_margin", config.DEFAULT_FAMILY_MARGIN))
    boost_cls = str(fam_meta.get("boost_class", config.DEFAULT_FAMILY_BOOST_CLASS))
    base_cls = str(fam_meta.get("base_class", config.DEFAULT_FAMILY_BASE_CLASS))

    fam_proba = bundle.clf_family.predict_proba(x_family)[0]
    fam_labels, fam_proba_dict = _aligned_proba_dict(bundle.clf_family, bundle.le_family, fam_proba)
    fam_pred, fam_conf, margin_triggered = apply_family_margin(
        fam_proba, fam_labels, boost_class=boost_cls, base_class=base_cls, margin=margin
    )

    # ── Level 2: Failure Mechanism (Hierarchically Masked by Level 1) ──
    mech_proba = bundle.clf_mechanism.predict_proba(x_mech)[0]
    mech_labels, _ = _aligned_proba_dict(bundle.clf_mechanism, bundle.le_mechanism, mech_proba)
    mech_pred, mech_conf, mech_proba_dict, mask_adjusted = mask_mechanisms_for_family(
        mech_proba, mech_labels, fam_pred, bundle.family_to_mechanisms
    )

    # ── Level 3: Specific Root Cause (RAG consensus) ───────────────────
    rag_level_3 = infer_specific_cause_from_rag(similar_cases or [])

    # ── Duration Regression ────────────────────────────────────────────
    duration_hr = round(max(0.05, float(bundle.reg_duration.predict(x_dur)[0])), 2)

    # ── Severity Classification ────────────────────────────────────────
    sev_meta = bundle.metadata.get("severity", {})
    high_thr = float(sev_meta.get("high_threshold", config.DEFAULT_SEVERITY_HIGH_THRESHOLD))

    sev_proba = bundle.clf_severity.predict_proba(x_sev)[0]
    sev_labels, sev_proba_dict = _aligned_proba_dict(bundle.clf_severity, bundle.le_severity, sev_proba)
    severity, high_promoted = apply_severity_threshold(sev_proba, sev_labels, high_threshold=high_thr)

    level_1 = {
        "cause_family": fam_pred,
        "confidence": round(fam_conf, 3),
        "margin_rule_applied": margin_triggered,
        "all_proba": fam_proba_dict,
    }
    level_2 = {
        "failure_mechanism": mech_pred,
        "confidence": round(mech_conf, 3),
        "hierarchy_masked": True,
        "mask_adjusted_top1": mask_adjusted,
        "all_proba": mech_proba_dict,
    }

    ml_rag_conflict = detect_ml_rag_conflict(level_1, similar_cases or [], bundle.taxonomy_map)

    warning = (
        "Low family confidence — human review recommended"
        if fam_conf < config.DEFAULT_LOW_CONFIDENCE_THRESHOLD
        else None
    )

    return {
        "hierarchical": {
            "level_1": level_1,
            "level_2": level_2,
            "level_3": rag_level_3,
        },
        "duration_hr": duration_hr,
        "severity": severity,
        "severity_proba": sev_proba_dict,
        "high_threshold_applied": high_promoted,
        "confidence": round(fam_conf, 3),
        "warning": warning,
        "ml_rag_conflict": ml_rag_conflict,
    }
