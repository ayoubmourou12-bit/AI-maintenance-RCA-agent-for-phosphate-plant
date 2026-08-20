import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import joblib, faiss, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json
from collections import Counter,defaultdict


BASE = Path(__file__).parent.parent / "notebooks/models"
_hier_path = BASE / "clf_family.pkl"
if _hier_path.exists():
    clf_family    = joblib.load(BASE / "clf_family.pkl")
    clf_mechanism = joblib.load(BASE / "clf_mechanism.pkl")
    le_family     = joblib.load(BASE / "le_family.pkl")
    le_mechanism  = joblib.load(BASE / "le_mechanism.pkl")
    with open(BASE / "taxonomy.json") as f:
        TAXONOMY_MAP = json.load(f)

    # ── Lire les vrais N_STRUCT pour ces modèles ──────────────────
    N_STRUCT_FAMILY = clf_family.n_features_in_    - 384
    N_STRUCT_MECH   = clf_mechanism.n_features_in_ - 384

    HIERARCHICAL_AVAILABLE = True
    print(f"[services] Hierarchical models loaded | "
          f"family_struct={N_STRUCT_FAMILY} mech_struct={N_STRUCT_MECH}")
else:
    HIERARCHICAL_AVAILABLE = False
    print("[services] Hierarchical models not found — flat prediction only")
# ── Load artifacts ────────────────────────────────────────────────
clf_cause    = joblib.load(BASE / "clf_cause_v2.pkl")
clf_sev      = joblib.load(BASE / "clf_severity_v2.pkl")
reg_duration = joblib.load(BASE / "reg_duration_v2.pkl")
encoders     = joblib.load(BASE / "label_encoders.pkl")
index        = faiss.read_index(str(BASE / "maintenance_faiss_v2.index"))
df_ml        = pd.read_parquet(BASE / "df_ml.parquet")
embed_model  = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

le_cause = encoders["cause"]
le_sev   = encoders["severity"]
enc      = encoders["cat_cols"]

N_EMBED      = 384
N_STRUCT_CLF = clf_cause.n_features_in_    - N_EMBED  # 9
N_STRUCT_REG = reg_duration.n_features_in_ - N_EMBED  # 8
N_STRUCT_SEV = clf_sev.n_features_in_      - N_EMBED

print(f"[services] clf_struct={N_STRUCT_CLF} | reg_struct={N_STRUCT_REG} | sev_struct={N_STRUCT_SEV} | embed={N_EMBED}")

# ── Helpers ───────────────────────────────────────────────────────
def safe_encode(le, val: str) -> int:
    classes = list(le.classes_)
    return classes.index(val) if val in classes else 0


def _struct_vals(equipment, equipment_type, area, department):
    """All 9 possible structured values in training order."""
    return [
        safe_encode(enc["Equipement Name"],  equipment),       # 0
        safe_encode(enc["Equipment Type"],   equipment_type),  # 1
        safe_encode(enc["AREA"],             area),            # 2
        safe_encode(enc["Departement"],      department),      # 3
        0,  # Month_enc                                        # 4
        0,  # Weekday_enc                                      # 5
        0,  # Hour                                             # 6
        0,  # Repair_Time_hr / Equipment_Failure_Freq          # 7
        0,  # MTBF_hr                                         # 8
    ]


def build_feature_vector(description, equipment, equipment_type, area, department, n_struct):
    vals   = _struct_vals(equipment, equipment_type, area, department)
    struct = np.array([vals[:n_struct]], dtype=float)
    q_vec  = embed_model.encode(
        [description], normalize_embeddings=True
    ).astype(np.float32)
    return np.hstack([struct, q_vec])


# ── Service functions ─────────────────────────────────────────────
def predict_failure(description, equipment="", equipment_type="", area="", department=""):
    x_clf = build_feature_vector(description, equipment, equipment_type, area, department, N_STRUCT_CLF)
    x_reg = build_feature_vector(description, equipment, equipment_type, area, department, N_STRUCT_REG)
    x_sev = build_feature_vector(description, equipment, equipment_type, area, department, N_STRUCT_SEV)

    cause    = le_cause.inverse_transform(clf_cause.predict(x_clf))[0]
    duration = round(float(reg_duration.predict(x_reg)[0]), 2)
    severity = le_sev.inverse_transform(clf_sev.predict(x_sev))[0]
    proba    = {
        cls: round(float(p), 3)
        for cls, p in zip(le_cause.classes_, clf_cause.predict_proba(x_clf)[0])
    }

    confidence = max(proba.values())
    warning    = "Low confidence — human review recommended" if confidence < 0.40 else None

    return {
        "cause":       cause,
        "duration_hr": duration,
        "severity":    severity,
        "cause_proba": proba,
        "confidence":  round(confidence, 3),
        "warning":     warning
    }


def retrieve_similar(description, top_k=5):
    q_vec = embed_model.encode(
        [description], normalize_embeddings=True
    ).astype(np.float32)
    scores, indices = index.search(q_vec, top_k)
    results = df_ml.iloc[indices[0]].copy()
    results["similarity"] = scores[0]

   

    # Only return cases that have a real action
    results["Action"]=(results["Action"]
        .astype(str)
        .str.strip()
        .replace({"nan": None, "none": None,
                  "None": None, "": None, "NaN": None})
    ) 
        
    cols      = ["Description", "Cause", "Action",
                 "Repair_Time_hr", "Equipement Name", "Departement", "similarity"]
    available = [c for c in cols if c in results.columns]
   
    return results[available].to_dict(orient="records")
GENERIC_NAMES = {"", "nan", "none", "general", "n/a", "na"}

def extract_equipment_from_similar(similar_cases: list,
                                    equipment_hint: str = "") -> str:
    """
    Retourne le nom d'équipement le plus probable.
    Priorité :
      1. hint fourni et trouvé dans le DataFrame
      2. nom le plus fréquent/similaire dans les cas similaires
    """
    col_eq = "Equipement Name"

    # 1. Hint utilisateur valide
    if equipment_hint and equipment_hint.strip():
        rows = df_ml[df_ml[col_eq] == equipment_hint]
        if not rows.empty:
            return equipment_hint

    # 2. Vote pondéré depuis les cas similaires
    if not similar_cases:
        return equipment_hint or ""

    scores: dict[str, float] = defaultdict(float)
    for case in similar_cases:
        eq  = str(case.get("Equipement Name", "") or "").strip()
        sim = float(case.get("similarity", 0))
        if eq.lower() in GENERIC_NAMES:
            continue
        scores[eq] += sim

    if not scores:
        return equipment_hint or ""

    return max(scores, key=scores.get)


def get_equipment_candidates(similar_cases: list) -> list[dict]:
    """Tous les équipements candidats avec score, pour affichage Streamlit."""
    scores: dict[str, dict] = defaultdict(lambda: {"score": 0.0, "count": 0})

    for case in similar_cases:
        eq  = str(case.get("Equipement Name", "") or "").strip()
        sim = float(case.get("similarity", 0))
        if eq.lower() in GENERIC_NAMES:
            continue
        scores[eq]["score"] += sim
        scores[eq]["count"] += 1

    candidates = [
        {
            "equipment": eq,
            "score":     round(d["score"], 3),
            "count":     d["count"],
            "avg_sim":   round(d["score"] / d["count"], 3)
        }
        for eq, d in scores.items()
    ]
    return sorted(candidates, key=lambda x: x["score"], reverse=True)


def equipment_kpis(equipment_name: str):
    if not equipment_name or equipment_name.strip() == "":
        return {"error": "No equipment name provided"}

    col_eq = "Equipement Name" if "Equipement Name" in df_ml.columns else df_ml.columns[0]

    # ── 1. Correspondance exacte ──────────────────────────────────
    rows = df_ml[df_ml[col_eq] == equipment_name]

    # ── 2. Correspondance insensible à la casse ───────────────────
    if rows.empty:
        rows = df_ml[
            df_ml[col_eq].str.lower() == equipment_name.lower()
        ]

    # ── 3. Correspondance partielle (contains) ────────────────────
    if rows.empty:
        mask = df_ml[col_eq].str.contains(
            equipment_name, case=False, na=False, regex=False
        )
        rows = df_ml[mask]

    # ── 4. Recherche inversée (le nom DB contenu dans la requête) ─
    if rows.empty:
        eq_lower  = equipment_name.lower()
        mask = df_ml[col_eq].apply(
            lambda x: str(x).lower() in eq_lower
            if pd.notna(x) and str(x).strip() != "" else False
        )
        rows = df_ml[mask]

    # ── 5. Similarité token (fallback) ───────────────────────────
    if rows.empty:
        from difflib import get_close_matches
        all_names     = df_ml[col_eq].dropna().unique().tolist()
        close_matches = get_close_matches(
            equipment_name, all_names,
            n=3, cutoff=0.50
        )
        if close_matches:
            rows          = df_ml[df_ml[col_eq].isin(close_matches)]
            matched_names = close_matches
        else:
            # Rien trouvé — retourner les noms disponibles pour aider
            sample = df_ml[col_eq].dropna().unique()[:20].tolist()
            return {
                "error":              f"Equipment '{equipment_name}' not found",
                "available_samples":  sample,
                "suggestion":         "Use exact name from available_samples"
            }
    else:
        matched_names = rows[col_eq].unique().tolist()

    # ── Calcul KPIs ───────────────────────────────────────────────
    mttr  = float(rows["Repair_Time_hr"].mean()) if "Repair_Time_hr" in rows.columns else 0
    mtbf  = float(rows["MTBF_hr"].mean(skipna=True)) if "MTBF_hr" in rows.columns else 0
    avail = round(mtbf / (mtbf + mttr) * 100, 2) if (mtbf + mttr) > 0 else 0

    return {
        "equipment":           equipment_name,
        "matched_as":          matched_names,     # ← noms réels utilisés
        "failures":            int(len(rows)),
        "mttr_hr":             round(mttr, 2),
        "mtbf_hr":             round(mtbf, 2),
        "availability_pct":    avail,
        "last_5_causes":       rows["Cause"].dropna().tail(5).tolist()
                               if "Cause" in rows.columns else []
    }

def get_shap_values(description, equipment="", equipment_type="", area="", department=""):
    import shap, numpy as np
    x          = build_feature_vector(description, equipment, equipment_type, area, department, N_STRUCT_CLF)
    explainer  = shap.TreeExplainer(clf_cause)
    shap_vals  = explainer.shap_values(x)
    pred_class = int(clf_cause.predict(x)[0])

    # shap_vals peut être : list[ndarray] (multi-class) ou ndarray (binaire)
    if isinstance(shap_vals, list):
        vals = np.array(shap_vals[pred_class]).flatten()   # (1, N) → (N,)
    else:
        vals = np.array(shap_vals).flatten()

    struct_names = [
        "Equipment", "Equipment Type", "Area", "Department",
        "Month", "Weekday", "Hour", "Repair Time", "MTBF"
    ][:N_STRUCT_CLF]

    return {
        "feature_names":   struct_names,
        "shap_values":     [float(v) for v in vals[:N_STRUCT_CLF]],  # list de floats purs
        "predicted_class": le_cause.inverse_transform([pred_class])[0]
    }
def _infer_specific_cause_from_rag(similar_cases: list,
                                    min_similarity: float = 0.50,
                                    min_agreement:  int   = 2) -> dict:
    candidates = [
        c["Cause"] for c in similar_cases
        if c.get("similarity", 0) >= min_similarity
        and c.get("Cause")
        and str(c["Cause"]) not in ("other", "None", "nan", "")
    ]
    if not candidates:
        return {"specific_cause": None, "evidence": "insufficient_similarity"}

    counts     = Counter(candidates)
    top_cause, top_count = counts.most_common(1)[0]

    if top_count >= min_agreement:
        return {
            "specific_cause": top_cause,
            "evidence":       f"{top_count}/{len(candidates)} similar cases agree",
            "confidence":     round(top_count / len(candidates), 2)
        }
    return {
        "specific_cause": None,
        "evidence":       "no_consensus",
        "candidates":     dict(counts.most_common(3))
    }


def predict_hierarchical(description, equipment="", equipment_type="",
                          area="", department="", similar_cases=None):
    """
    Pipeline hiérarchique 3 niveaux.
    Niveau 1 : famille (ML)
    Niveau 2 : mécanisme (ML)
    Niveau 3 : cause spécifique (RAG)
    """
    if not HIERARCHICAL_AVAILABLE:
        return None

    x_family = build_feature_vector(description, equipment, equipment_type,
                                     area, department, N_STRUCT_FAMILY)
    x_mech   = build_feature_vector(description, equipment, equipment_type,
                                     area, department, N_STRUCT_MECH)

    # Niveau 1 — Famille
    fam_proba = clf_family.predict_proba(x_family)[0]
    fam_pred  = le_family.classes_[fam_proba.argmax()]
    fam_conf  = round(float(fam_proba.max()), 3)

    # Niveau 2 — Mécanisme
    mech_proba = clf_mechanism.predict_proba(x_mech)[0]
    mech_pred  = le_mechanism.classes_[mech_proba.argmax()]
    mech_conf  = round(float(mech_proba.max()), 3)

    # Niveau 3 — RAG
    rag = _infer_specific_cause_from_rag(similar_cases or [])

    return {
        "level_1": {
            "cause_family": fam_pred,
            "confidence":   fam_conf,
            "all_proba":    {c: round(float(p), 3)
                             for c, p in zip(le_family.classes_, fam_proba)}
        },
        "level_2": {
            "failure_mechanism": mech_pred,
            "confidence":        mech_conf,
            "all_proba":         {c: round(float(p), 3)
                                  for c, p in zip(le_mechanism.classes_, mech_proba)}
        },
        "level_3": rag
    }