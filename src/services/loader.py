from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config


def _resolve_path(primary: Path, legacy: Path) -> Path:
    if primary.exists():
        return primary
    if legacy.exists():
        return legacy
    raise FileNotFoundError(
        f"Required artifact not found at '{primary}' or legacy path '{legacy}'. "
        "Run notebooks/maintenance_pipeline.ipynb to generate production artifacts."
    )


def _build_equipment_lookups(df_ml: pd.DataFrame) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
    """Precompute per-equipment failure counts and most-frequent Area/Type/Department."""
    freq_map: dict[str, float] = {}
    meta_map: dict[str, dict[str, str]] = {}

    if "Equipement Name" not in df_ml.columns:
        return freq_map, meta_map

    valid = df_ml.dropna(subset=["Equipement Name"])
    counts = valid["Equipement Name"].value_counts()
    freq_map = {str(k).strip(): float(v) for k, v in counts.items()}

    meta_cols = [c for c in ("Equipment Type", "AREA", "Departement") if c in valid.columns]
    if meta_cols:
        for eq_name, grp in valid.groupby("Equipement Name"):
            entry: dict[str, str] = {}
            for col in meta_cols:
                modes = grp[col].dropna()
                modes = modes[modes.astype(str).str.strip() != ""]
                if not modes.empty:
                    entry[col] = str(modes.mode().iloc[0]).strip()
            meta_map[str(eq_name).strip()] = entry

    return freq_map, meta_map


def build_family_to_mechanisms(taxonomy_map: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    mapping: dict[str, set[str]] = {}
    for entry in taxonomy_map.values():
        fam = entry.get("family")
        mech = entry.get("mechanism")
        if fam and mech:
            mapping.setdefault(fam, set()).add(mech)
    return {k: sorted(v) for k, v in mapping.items()}


def _compose_lexical_corpus(df_ml: pd.DataFrame) -> list[str]:
    descs = df_ml["Description"].fillna("").astype(str) if "Description" in df_ml.columns else pd.Series([""] * len(df_ml))
    eqs = df_ml["Equipement Name"].fillna("").astype(str) if "Equipement Name" in df_ml.columns else pd.Series([""] * len(df_ml))
    areas = df_ml["AREA"].fillna("").astype(str) if "AREA" in df_ml.columns else pd.Series([""] * len(df_ml))
    return (descs + " " + eqs + " " + areas).tolist()


def build_tfidf_index(df_ml: pd.DataFrame) -> tuple[TfidfVectorizer | None, Any]:
    if len(df_ml) == 0:
        return None, None
    corpus = _compose_lexical_corpus(df_ml)
    vec = TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[\w\-']{2,}\b",
        max_features=12000,
    )
    try:
        mat = vec.fit_transform(corpus)
        return vec, mat
    except ValueError:
        return None, None


@dataclass
class ArtifactBundle:
    clf_family: Any
    clf_mechanism: Any
    reg_duration: Any
    clf_severity: Any
    le_family: Any
    le_mechanism: Any
    le_severity: Any
    cat_encoders: dict[str, Any]
    faiss_index: Any
    df_ml: pd.DataFrame
    embed_model: Any
    taxonomy_map: dict[str, dict[str, str]]
    metadata: dict[str, Any]
    embedding_model_name: str = config.EMBEDDING_MODEL_NAME
    equipment_freq_map: dict[str, float] = field(default_factory=dict)
    equipment_meta_map: dict[str, dict[str, str]] = field(default_factory=dict)
    family_to_mechanisms: dict[str, list[str]] = field(default_factory=dict)
    tfidf_vectorizer: Any = None
    tfidf_matrix: Any = None
    shap_explainer: Any = None
    artifact_source: str = "artifacts"
    feedback_rag_count: int = 0
    _rag_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def n_embed(self) -> int:
        if "n_embed" in self.metadata:
            return int(self.metadata["n_embed"])
        if self.faiss_index is not None and hasattr(self.faiss_index, "d"):
            return int(self.faiss_index.d)
        return config.N_EMBED

    def n_struct_for(self, model: Any) -> int:
        return int(model.n_features_in_) - self.n_embed


def append_feedback_to_rag(bundle: ArtifactBundle, record: dict[str, Any]) -> bool:
    """
    Immediately index a confirmed technician feedback record into the live FAISS + TF-IDF RAG store.
    Enables zero-wait learning from the very first field confirmation.
    """
    desc = str(record.get("description") or "").strip()
    if not desc or bundle.faiss_index is None or bundle.embed_model is None:
        return False

    from src.services.features import encode_description

    passage_vec = encode_description(bundle, desc, is_query=False)

    new_row = {
        "Description": desc,
        "Cause": record.get("confirmed_cause"),
        "Cause_Family": record.get("confirmed_family") or "Unknown",
        "Cause_Mechanism": record.get("confirmed_mechanism") or "Insufficient data",
        "Action": record.get("rca_summary") or None,
        "Repair_Time_hr": record.get("confirmed_duration"),
        "Equipement Name": (record.get("equipment") or "").strip() or None,
        "AREA": (record.get("area") or "").strip() or None,
        "Departement": None,
        "Is_Planned_Shutdown": False,
        "From_Feedback": True,
    }

    with bundle._rag_lock:
        bundle.faiss_index.add(passage_vec)
        next_idx = len(bundle.df_ml)
        for col in bundle.df_ml.columns:
            bundle.df_ml.loc[next_idx, col] = new_row.get(col, None)
        bundle.df_ml = bundle.df_ml.reset_index(drop=True)

        # Rebuild compact TF-IDF matrix (~30ms on ~2,500 rows) so lexical search sees new feedback immediately
        bundle.tfidf_vectorizer, bundle.tfidf_matrix = build_tfidf_index(bundle.df_ml)

        eq = new_row["Equipement Name"]
        if eq:
            bundle.equipment_freq_map[eq] = bundle.equipment_freq_map.get(eq, 0.0) + 1.0
        bundle.feedback_rag_count += 1
    return True


def _replay_feedback_into_rag(bundle: ArtifactBundle, feedback_file: Path) -> int:
    if not feedback_file.exists():
        return 0
    added = 0
    try:
        with open(feedback_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if append_feedback_to_rag(bundle, rec):
                    added += 1
    except Exception as exc:
        print(f"[loader] Warning: could not replay feedback into RAG: {exc}")
    return added


_BUNDLE: ArtifactBundle | None = None


def load_bundle() -> ArtifactBundle:
    """Load all production models, encoders, FAISS + TF-IDF indexes, data, and metadata once."""
    using_new = (config.MODELS_DIR / "clf_family.pkl").exists()
    source_label = "artifacts" if using_new else "notebooks/models (legacy fallback)"

    clf_family = joblib.load(
        _resolve_path(config.MODELS_DIR / "clf_family.pkl", config.LEGACY_MODELS_DIR / "clf_family.pkl")
    )
    clf_mechanism = joblib.load(
        _resolve_path(config.MODELS_DIR / "clf_mechanism.pkl", config.LEGACY_MODELS_DIR / "clf_mechanism.pkl")
    )
    reg_duration = joblib.load(
        _resolve_path(config.MODELS_DIR / "reg_duration.pkl", config.LEGACY_MODELS_DIR / "reg_duration_v2.pkl")
    )
    clf_severity = joblib.load(
        _resolve_path(config.MODELS_DIR / "clf_severity.pkl", config.LEGACY_MODELS_DIR / "clf_severity_v2.pkl")
    )

    le_family = joblib.load(
        _resolve_path(config.ENCODERS_DIR / "le_family.pkl", config.LEGACY_MODELS_DIR / "le_family.pkl")
    )
    le_mechanism = joblib.load(
        _resolve_path(config.ENCODERS_DIR / "le_mechanism.pkl", config.LEGACY_MODELS_DIR / "le_mechanism.pkl")
    )

    raw_encoders = joblib.load(
        _resolve_path(
            config.ENCODERS_DIR / "label_encoders.pkl",
            config.LEGACY_MODELS_DIR / "label_encoders.pkl",
        )
    )
    cat_encoders = raw_encoders["cat_cols"] if isinstance(raw_encoders, dict) and "cat_cols" in raw_encoders else raw_encoders

    le_sev_path = config.ENCODERS_DIR / "le_severity.pkl"
    if le_sev_path.exists():
        le_severity = joblib.load(le_sev_path)
    elif isinstance(raw_encoders, dict) and "severity" in raw_encoders:
        le_severity = raw_encoders["severity"]
    else:
        raise FileNotFoundError("Severity LabelEncoder not found.")

    faiss_path = _resolve_path(
        config.RAG_DIR / "maintenance_faiss.index",
        config.LEGACY_MODELS_DIR / "maintenance_faiss_v2.index",
    )
    faiss_index = faiss.read_index(str(faiss_path))

    df_path = _resolve_path(
        config.PROCESSED_DATA_PATH,
        config.LEGACY_MODELS_DIR / "df_ml.parquet",
    )
    df_ml = pd.read_parquet(df_path).reset_index(drop=True)
    if "From_Feedback" not in df_ml.columns:
        df_ml["From_Feedback"] = False

    tax_path = _resolve_path(
        config.TAXONOMY_PATH,
        config.LEGACY_MODELS_DIR / "taxonomy.json",
    )
    with open(tax_path, "r", encoding="utf-8") as f:
        taxonomy_map = json.load(f)

    metadata: dict[str, Any] = {}
    for mp in (
        config.METADATA_DIR / "model_metadata.json",
        config.LEGACY_MODELS_DIR / "family_mechanism_metadata.json",
    ):
        if mp.exists():
            with open(mp, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            break

    embed_name = metadata.get("embedding_model", config.EMBEDDING_MODEL_NAME)
    from sentence_transformers import SentenceTransformer

    embed_model = SentenceTransformer(embed_name)

    freq_map, meta_map = _build_equipment_lookups(df_ml)
    fam_to_mech = build_family_to_mechanisms(taxonomy_map)
    tfidf_vec, tfidf_mat = build_tfidf_index(df_ml)

    bundle = ArtifactBundle(
        clf_family=clf_family,
        clf_mechanism=clf_mechanism,
        reg_duration=reg_duration,
        clf_severity=clf_severity,
        le_family=le_family,
        le_mechanism=le_mechanism,
        le_severity=le_severity,
        cat_encoders=cat_encoders,
        faiss_index=faiss_index,
        df_ml=df_ml,
        embed_model=embed_model,
        taxonomy_map=taxonomy_map,
        metadata=metadata,
        embedding_model_name=embed_name,
        equipment_freq_map=freq_map,
        equipment_meta_map=meta_map,
        family_to_mechanisms=fam_to_mech,
        tfidf_vectorizer=tfidf_vec,
        tfidf_matrix=tfidf_mat,
        artifact_source=source_label,
    )

    replayed = _replay_feedback_into_rag(bundle, config.FEEDBACK_FILE)
    print(
        f"[loader] Loaded '{source_label}' | embed={embed_name} | "
        f"faiss={faiss_index.ntotal} (+{replayed} feedback) | "
        f"hybrid_tfidf={tfidf_vec is not None}"
    )
    return bundle


def get_bundle() -> ArtifactBundle:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_bundle()
    return _BUNDLE


def set_bundle(bundle: ArtifactBundle | None) -> None:
    """Allow dependency injection in unit tests."""
    global _BUNDLE
    _BUNDLE = bundle
