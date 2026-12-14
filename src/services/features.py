from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from src.services.loader import ArtifactBundle


STRUCT_FEATURE_LABELS = [
    "Equipment",
    "Equipment Type",
    "Area",
    "Department",
    "Month",
    "Weekday",
    "Hour",
    "Failure Frequency",
    "MTBF",
]


def format_text_for_embedding(text: str, model_name: str, is_query: bool = True) -> str:
    """Apply E5 instruction prefixes ('query: ' / 'passage: ') when using an E5 embedding model."""
    cleaned = (text or "").strip()
    if "e5" in (model_name or "").lower():
        prefix = "query: " if is_query else "passage: "
        if not cleaned.lower().startswith(("query:", "passage:")):
            return f"{prefix}{cleaned}"
    return cleaned


def safe_encode(encoder: Any | None, value: str | None, default: int = 0) -> int:
    """Encode a categorical string safely, falling back cleanly for unseen values."""
    if encoder is None:
        return default
    cleaned = (value or "").strip()
    if not cleaned:
        cleaned = "Unknown"
    classes = list(encoder.classes_)
    if cleaned in classes:
        return classes.index(cleaned)
    lower_map = {str(c).lower(): idx for idx, c in enumerate(classes)}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]
    if "Unknown" in classes:
        return classes.index("Unknown")
    return default


def enrich_metadata_from_equipment(
    bundle: ArtifactBundle,
    equipment: str = "",
    equipment_type: str = "",
    area: str = "",
    department: str = "",
) -> dict[str, str]:
    """Fill missing Equipment Type / Area / Department from known historical equipment metadata."""
    eq = (equipment or "").strip()
    eq_meta = bundle.equipment_meta_map.get(eq, {})
    return {
        "equipment": eq,
        "equipment_type": (equipment_type or "").strip() or eq_meta.get("Equipment Type", ""),
        "area": (area or "").strip() or eq_meta.get("AREA", ""),
        "department": (department or "").strip() or eq_meta.get("Departement", ""),
    }


def _structured_values(
    bundle: ArtifactBundle,
    equipment: str = "",
    equipment_type: str = "",
    area: str = "",
    department: str = "",
    timestamp: datetime | None = None,
) -> list[float]:
    """Build report-time structured features in canonical training order (no leakage)."""
    ts = timestamp or datetime.now()
    enc = bundle.cat_encoders

    month_name = ts.strftime("%B")
    weekday_name = ts.strftime("%A")
    hour = float(ts.hour)

    eq_clean = (equipment or "").strip()
    failure_freq = float(bundle.equipment_freq_map.get(eq_clean, 0.0))

    return [
        float(safe_encode(enc.get("Equipement Name"), eq_clean)),
        float(safe_encode(enc.get("Equipment Type"), equipment_type)),
        float(safe_encode(enc.get("AREA"), area)),
        float(safe_encode(enc.get("Departement"), department)),
        float(safe_encode(enc.get("Month"), month_name, default=ts.month - 1)),
        float(safe_encode(enc.get("Weekday"), weekday_name, default=ts.weekday())),
        hour,
        failure_freq,
        0.0,  # Legacy slot 8 (only used if loading old 9-feature fallback models)
    ]


def encode_description(
    bundle: ArtifactBundle, description: str, is_query: bool = True
) -> np.ndarray:
    formatted = format_text_for_embedding(
        description, bundle.embedding_model_name, is_query=is_query
    )
    vec = bundle.embed_model.encode([formatted], normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


def build_feature_vector(
    bundle: ArtifactBundle,
    description: str,
    equipment: str = "",
    equipment_type: str = "",
    area: str = "",
    department: str = "",
    n_struct: int = 8,
    timestamp: datetime | None = None,
    q_vec: np.ndarray | None = None,
) -> np.ndarray:
    vals = _structured_values(
        bundle,
        equipment=equipment,
        equipment_type=equipment_type,
        area=area,
        department=department,
        timestamp=timestamp,
    )
    struct = np.array([vals[:n_struct]], dtype=np.float32)
    emb = q_vec if q_vec is not None else encode_description(bundle, description, is_query=True)
    return np.hstack([struct, emb])
