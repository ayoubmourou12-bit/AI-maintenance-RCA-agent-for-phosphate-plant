import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier

BASE        = Path("notebooks/models")
FEEDBACK    = BASE / "feedback_log.jsonl"
MIN_SAMPLES = 10   # réentraîner seulement si au moins 10 nouveaux exemples

# ── Charger le feedback ───────────────────────────────────────────
records = []
with open(FEEDBACK, encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

df_fb = pd.DataFrame(records)
print(f"Total feedback : {len(df_fb)} | Corrections : {df_fb['is_correction'].sum()}")

if len(df_fb) < MIN_SAMPLES:
    print(f"Pas assez d'exemples ({len(df_fb)} < {MIN_SAMPLES}). Arrêt.")
    exit()

# ── Encoder les nouvelles descriptions ───────────────────────────
embed_model    = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
new_embeddings = embed_model.encode(
    df_fb["description"].tolist(),
    normalize_embeddings=True
).astype(np.float32)

# ── Charger le dataset original et les encoders ───────────────────
df_orig  = pd.read_parquet(BASE / "df_ml.parquet")
emb_orig = np.load(BASE / "embeddings.npy").astype(np.float32)
encoders = joblib.load(BASE / "label_encoders.pkl")
le_cause = encoders["cause"]
enc      = encoders["cat_cols"]

def safe_encode(le, val):
    classes = list(le.classes_)
    return classes.index(val) if val in classes else 0

struct_fb = np.array([[
    safe_encode(enc["Equipement Name"], row.get("equipment", "")),
    safe_encode(enc["Equipment Type"],  ""),
    safe_encode(enc["AREA"],            row.get("area", "")),
    safe_encode(enc["Departement"],     ""),
    0, 0, 0, 0, 0
] for _, row in df_fb.iterrows()], dtype=float)

X_fb = np.hstack([struct_fb, new_embeddings])

# Ajouter les nouvelles classes inconnues au LabelEncoder
all_causes = list(le_cause.classes_)
new_causes = [c for c in df_fb["confirmed_cause"].unique() if c not in all_causes]
if new_causes:
    print(f"Nouvelles classes détectées : {new_causes}")
    all_causes.extend(new_causes)
    le_cause.classes_ = np.array(sorted(all_causes))

y_fb = le_cause.transform(df_fb["confirmed_cause"])

# ── Combiner original + feedback (feedback pondéré 3x) ────────────
STRUCT_COLS = [
    "Equipement Name_enc", "Equipment Type_enc", "AREA_enc", "Departement_enc",
    "Month_enc", "Weekday_enc", "Hour", "Repair_Time_hr", "MTBF_hr"
]
X_orig     = np.hstack([df_orig[STRUCT_COLS].fillna(0).values, emb_orig])
mask_cause = df_orig["Cause"].notna()
X_orig_c   = X_orig[mask_cause]
y_orig_c   = le_cause.transform(
    df_orig.loc[mask_cause, "Cause"].map(
        lambda x: x if x in le_cause.classes_ else "other"
    )
)

X_combined = np.vstack([X_orig_c, X_fb, X_fb, X_fb])   # feedback pondéré 3x
y_combined = np.concatenate([y_orig_c, y_fb, y_fb, y_fb])

print(f"Dataset combiné : {len(X_combined)} exemples")

# ── Réentraîner ───────────────────────────────────────────────────
clf_new = RandomForestClassifier(
    n_estimators  = 300,
    class_weight  = "balanced",
    n_jobs        = -1,
    random_state  = 42
)
clf_new.fit(X_combined, y_combined)

# ── Sauvegarder ───────────────────────────────────────────────────
joblib.dump(clf_new, BASE / "clf_cause_v3.pkl")
encoders["cause"] = le_cause
joblib.dump(encoders, BASE / "label_encoders.pkl")

print("Modele re-entraine et sauvegarde : clf_cause_v3.pkl")
print(f"Classes apres retrain : {len(le_cause.classes_)}")