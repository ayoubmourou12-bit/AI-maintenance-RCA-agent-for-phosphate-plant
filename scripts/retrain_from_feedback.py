"""Offline retraining script driven by technician field feedback (Late Fusion v3.0).

Usage:
    python scripts/retrain_from_feedback.py
    python scripts/retrain_from_feedback.py --min-samples 5 --weight 3.0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src import config
from src.services.features import format_text_for_embedding, safe_encode
from src.services.models import LateFusionClassifier

STRUCT_COLS = [
    "Equipement Name_enc",
    "Equipment Type_enc",
    "AREA_enc",
    "Departement_enc",
    "Month_enc",
    "Weekday_enc",
    "Hour",
    "Equipment_Failure_Freq",
]


def load_feedback_records(feedback_file: Path) -> pd.DataFrame:
    if not feedback_file.exists():
        return pd.DataFrame()
    records = []
    with open(feedback_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def resolve_taxonomy(cause: str, taxonomy_map: dict) -> tuple[str | None, str | None]:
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


def build_feedback_features(
    df_fb: pd.DataFrame,
    df_orig: pd.DataFrame,
    cat_encoders: dict,
    embed_model: SentenceTransformer,
    embed_model_name: str,
) -> np.ndarray:
    freq_map = (
        df_orig["Equipement Name"].dropna().value_counts().to_dict()
        if "Equipement Name" in df_orig.columns
        else {}
    )
    struct_rows = []
    for _, row in df_fb.iterrows():
        ts = pd.to_datetime(row.get("timestamp"), errors="coerce")
        if pd.isna(ts):
            ts = datetime.now(timezone.utc)
        eq = str(row.get("equipment") or "").strip()
        area = str(row.get("area") or "").strip()
        struct_rows.append(
            [
                float(safe_encode(cat_encoders.get("Equipement Name"), eq)),
                float(safe_encode(cat_encoders.get("Equipment Type"), "")),
                float(safe_encode(cat_encoders.get("AREA"), area)),
                float(safe_encode(cat_encoders.get("Departement"), "")),
                float(safe_encode(cat_encoders.get("Month"), ts.strftime("%B"), default=ts.month - 1)),
                float(safe_encode(cat_encoders.get("Weekday"), ts.strftime("%A"), default=ts.weekday())),
                float(ts.hour),
                float(freq_map.get(eq, 0.0)),
            ]
        )

    passages = [
        format_text_for_embedding(t, embed_model_name, is_query=False)
        for t in df_fb["description"].fillna("").astype(str).tolist()
    ]
    fb_emb = embed_model.encode(passages, normalize_embeddings=True).astype(np.float32)

    return np.hstack([np.array(struct_rows, dtype=np.float32), fb_emb])


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain Late Fusion hierarchical models using field feedback.")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum mapped feedback rows required.")
    parser.add_argument("--weight", type=float, default=3.0, help="Sample weight for confirmed field feedback.")
    args = parser.parse_args()

    df_fb = load_feedback_records(config.FEEDBACK_FILE)
    if df_fb.empty:
        print(f"No feedback records found at {config.FEEDBACK_FILE}. Exiting.")
        return

    with open(config.TAXONOMY_PATH, "r", encoding="utf-8") as f:
        taxonomy_map = json.load(f)

    families, mechanisms = [], []
    for _, row in df_fb.iterrows():
        fam = row.get("confirmed_family")
        mech = row.get("confirmed_mechanism")
        if not fam or not mech:
            tf, tm = resolve_taxonomy(str(row.get("confirmed_cause") or ""), taxonomy_map)
            fam = fam or tf
            mech = mech or tm
        families.append(fam)
        mechanisms.append(mech)
    df_fb["resolved_family"] = families
    df_fb["resolved_mechanism"] = mechanisms

    df_fb_valid = df_fb[df_fb["resolved_family"].notna()].copy()
    corrections = int(df_fb["is_correction"].sum()) if "is_correction" in df_fb.columns else 0
    print(f"Total feedback: {len(df_fb)} | Mapped to taxonomy: {len(df_fb_valid)} | Corrections: {corrections}")

    if len(df_fb_valid) < args.min_samples:
        print(f"Not enough mapped feedback ({len(df_fb_valid)} < {args.min_samples}). Exiting.")
        return

    meta_path = config.METADATA_DIR / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    embed_name = meta.get("embedding_model", config.EMBEDDING_MODEL_NAME)

    df_orig = pd.read_parquet(config.PROCESSED_DATA_PATH).reset_index(drop=True)
    emb_orig = np.load(config.RAG_DIR / "embeddings.npy").astype(np.float32)
    raw_enc = joblib.load(config.ENCODERS_DIR / "label_encoders.pkl")
    cat_encoders = raw_enc["cat_cols"] if "cat_cols" in raw_enc else raw_enc
    le_family = joblib.load(config.ENCODERS_DIR / "le_family.pkl")
    le_mechanism = joblib.load(config.ENCODERS_DIR / "le_mechanism.pkl")

    embed_model = SentenceTransformer(embed_name)
    X_orig_all = np.hstack([df_orig[STRUCT_COLS].fillna(0).values.astype(np.float32), emb_orig])
    X_fb_all = build_feedback_features(df_fb_valid, df_orig, cat_encoders, embed_model, embed_name)

    backup_dir = config.MODELS_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for name in ("clf_family.pkl", "clf_mechanism.pkl"):
        src_path = config.MODELS_DIR / name
        if src_path.exists():
            shutil.copy2(src_path, backup_dir / f"{src_path.stem}_{stamp}.pkl")

    # ── Retrain Level 1: Late Fusion Cause Family ─────────────────────
    valid_fam_set = set(le_family.classes_)
    orig_fam_mask = df_orig["Cause_Family"].isin(valid_fam_set).values
    fb_fam_mask = df_fb_valid["resolved_family"].isin(valid_fam_set).values

    X_f_orig = X_orig_all[orig_fam_mask]
    y_f_orig = le_family.transform(df_orig.loc[orig_fam_mask, "Cause_Family"])
    X_f_fb = X_fb_all[fb_fam_mask]
    y_f_fb = le_family.transform(df_fb_valid.loc[fb_fam_mask, "resolved_family"])

    X_f_comb = np.vstack([X_f_orig, X_f_fb]) if len(X_f_fb) else X_f_orig
    y_f_comb = np.concatenate([y_f_orig, y_f_fb]) if len(X_f_fb) else y_f_orig
    sw_f = np.concatenate([np.ones(len(y_f_orig)), np.full(len(y_f_fb), args.weight)])

    clf_family_new = LateFusionClassifier(n_struct=len(STRUCT_COLS), random_state=42)
    clf_family_new.fit(X_f_comb, y_f_comb, sample_weight=sw_f)
    joblib.dump(clf_family_new, config.MODELS_DIR / "clf_family.pkl")
    print(f"Retrained LateFusion clf_family.pkl (alpha={clf_family_new.alpha_}) on {len(X_f_comb)} rows.")

    # ── Retrain Level 2: Late Fusion Failure Mechanism ────────────────
    valid_mech_set = set(le_mechanism.classes_)
    orig_mech_mask = df_orig["Cause_Mechanism"].isin(valid_mech_set).values
    fb_mech_mask = df_fb_valid["resolved_mechanism"].isin(valid_mech_set).values

    X_m_orig = X_orig_all[orig_mech_mask]
    y_m_orig = le_mechanism.transform(df_orig.loc[orig_mech_mask, "Cause_Mechanism"])
    X_m_fb = X_fb_all[fb_mech_mask]
    y_m_fb = le_mechanism.transform(df_fb_valid.loc[fb_mech_mask, "resolved_mechanism"])

    X_m_comb = np.vstack([X_m_orig, X_m_fb]) if len(X_m_fb) else X_m_orig
    y_m_comb = np.concatenate([y_m_orig, y_m_fb]) if len(X_m_fb) else y_m_orig
    sw_m = np.concatenate([np.ones(len(y_m_orig)), np.full(len(y_m_fb), args.weight)])

    clf_mech_new = LateFusionClassifier(n_struct=len(STRUCT_COLS), random_state=42)
    clf_mech_new.fit(X_m_comb, y_m_comb, sample_weight=sw_m)
    joblib.dump(clf_mech_new, config.MODELS_DIR / "clf_mechanism.pkl")
    print(f"Retrained LateFusion clf_mechanism.pkl (alpha={clf_mech_new.alpha_}) on {len(X_m_comb)} rows.")

    if meta_path.exists():
        meta["last_feedback_retrain_at"] = datetime.now(timezone.utc).isoformat()
        meta["feedback_samples_used"] = int(len(df_fb_valid))
        meta.setdefault("family", {})["blend_alpha_text"] = clf_family_new.alpha_
        meta.setdefault("mechanism", {})["blend_alpha_text"] = clf_mech_new.alpha_
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Done. Restart FastAPI to load the updated models.")


if __name__ == "__main__":
    main()
