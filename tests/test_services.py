import faiss
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.services.features import enrich_metadata_from_equipment, format_text_for_embedding, safe_encode
from src.services.kpis import equipment_kpis, search_equipment
from src.services.loader import ArtifactBundle, build_family_to_mechanisms, build_tfidf_index
from src.services.models import LateFusionClassifier, LateFusionDurationRegressor
from src.services.predictor import (
    apply_family_margin,
    apply_severity_threshold,
    mask_mechanisms_for_family,
)
from src.services.rag import detect_ml_rag_conflict, infer_specific_cause_from_rag, retrieve_similar


def _mini_bundle() -> ArtifactBundle:
    df = pd.DataFrame(
        {
            "Equipement Name": [
                "CONVOYEUR EXTRACTEUR 210A-BF-01 EX1",
                "CONVOYEUR EXTRACTEUR 210A-BF-01 EX1",
                "ROUE PELL 120G-RP-01",
                "General",
                "CONVOYEUR EXTRACTEUR 210A-BF-01 EX1",
            ],
            "Equipment Type": ["Conveyor", "Conveyor", "Reclaimer", "General", "Conveyor"],
            "AREA": ["Handling", "Handling", "Stockpile", "General", "Handling"],
            "Departement": ["Mécanique", "Electrique", "Mécanique", "General", "Process"],
            "Description": [
                "Chute blockage on conveyor EX1 due to wet phosphate",
                "Belt drift detected on EX1 tail pulley",
                "False trip on RP120 sensor TT9",
                "Planned shutdown for EX1 belt inspection and RP120 rake",
                None,
            ],
            "Cause": ["Blocked Chute", "Belt Drift", "Instrument False Trip", "Scheduled Maintenance", None],
            "Cause_Family": ["Process / Material", "Mechanical", "Instrumentation", "Operational", "Missing"],
            "Cause_Mechanism": [
                "Chute / Flow blockage",
                "Belt / Conveyor issue",
                "False trip / Interlock",
                "Planned maintenance",
                "Missing",
            ],
            "Action": ["Flush chute", "Align roller", "Reset sensor", None, "Rinçage"],
            "Repair_Time_hr": [1.0, 2.0, 0.5, 24.0, 0.2],
            "MTBF_hr": [20.0, 30.0, 50.0, 100.0, 15.0],
            "Is_Planned_Shutdown": [False, False, False, True, False],
            "From_Feedback": [False, False, False, False, False],
        }
    )
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(len(df), 384)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx = faiss.IndexFlatIP(384)
    idx.add(emb)

    tax = {
        "Blocked Chute": {"family": "Process / Material", "mechanism": "Chute / Flow blockage"},
        "Belt Drift": {"family": "Mechanical", "mechanism": "Belt / Conveyor issue"},
        "Instrument False Trip": {"family": "Instrumentation", "mechanism": "False trip / Interlock"},
    }
    vec, mat = build_tfidf_index(df)
    return ArtifactBundle(
        clf_family=None,
        clf_mechanism=None,
        reg_duration=None,
        clf_severity=None,
        le_family=None,
        le_mechanism=None,
        le_severity=None,
        cat_encoders={},
        faiss_index=idx,
        df_ml=df,
        embed_model=None,
        taxonomy_map=tax,
        metadata={},
        equipment_freq_map={"CONVOYEUR EXTRACTEUR 210A-BF-01 EX1": 2.0},
        equipment_meta_map={
            "CONVOYEUR EXTRACTEUR 210A-BF-01 EX1": {
                "Equipment Type": "Conveyor",
                "AREA": "Handling",
                "Departement": "Mécanique",
            }
        },
        family_to_mechanisms=build_family_to_mechanisms(tax),
        tfidf_vectorizer=vec,
        tfidf_matrix=mat,
    )


def test_e5_prefix_formatting():
    assert format_text_for_embedding("bourrage", "intfloat/multilingual-e5-small", is_query=True) == "query: bourrage"
    assert format_text_for_embedding("bourrage", "intfloat/multilingual-e5-small", is_query=False) == "passage: bourrage"
    assert format_text_for_embedding("bourrage", "paraphrase-multilingual-MiniLM-L12-v2", is_query=True) == "bourrage"


def test_late_fusion_models_fit_and_predict():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 8 + 384)).astype(np.float32)
    y = np.tile([0, 1, 2], 20)
    clf = LateFusionClassifier(n_struct=8, rf_n_estimators=20, random_state=42).fit(X, y)
    proba = clf.predict_proba(X[:5])
    assert proba.shape == (5, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert 0.0 <= clf.alpha_ <= 1.0

    y_dur = rng.uniform(0.2, 10.0, size=60)
    reg = LateFusionDurationRegressor(n_struct=8, random_state=42).fit(X, y_dur)
    preds = reg.predict(X[:5])
    assert preds.shape == (5,)
    assert np.all(preds >= 0.05)


def test_hierarchical_l1_to_l2_masking():
    mech_labels = ["Chute / Flow blockage", "False trip / Interlock", "Sensor / Instrument fault"]
    proba = np.array([0.60, 0.25, 0.15])  # Raw argmax is Process/Material mechanism
    fam_to_mech = {
        "Instrumentation": ["False trip / Interlock", "Sensor / Instrument fault"],
        "Process / Material": ["Chute / Flow blockage"],
    }
    pred, conf, masked_dict, changed = mask_mechanisms_for_family(
        proba, mech_labels, "Instrumentation", fam_to_mech
    )
    assert pred == "False trip / Interlock"
    assert changed is True
    assert set(masked_dict.keys()) == {"False trip / Interlock", "Sensor / Instrument fault"}
    assert round(sum(masked_dict.values()), 2) == 1.0


def test_hybrid_rag_excludes_planned_shutdowns_and_boosts_lexical_tag():
    bundle = _mini_bundle()
    q_vec = np.zeros((1, 384), dtype=np.float32)
    q_vec[0, 0] = 1.0
    results = retrieve_similar(
        bundle, "sensor TT9 false trip RP120", top_k=5, q_vec=q_vec, exclude_planned=True
    )
    causes = [r["Cause"] for r in results]
    assert "Scheduled Maintenance" not in causes
    assert all(r["Description"] and len(r["Description"]) >= 5 for r in results)
    assert results[0]["Equipement Name"] == "ROUE PELL 120G-RP-01"
    assert results[0]["lexical_similarity"] > 0.0


def test_apply_family_margin_and_severity_threshold():
    names = ["Electrical", "Instrumentation", "Mechanical", "Operational", "Process / Material"]
    pred, conf, triggered = apply_family_margin(np.array([0.05, 0.38, 0.04, 0.03, 0.50]), names, margin=0.15)
    assert pred == "Instrumentation" and triggered is True and round(conf, 2) == 0.38

    sev, promoted = apply_severity_threshold(np.array([0.22, 0.60, 0.18]), ["High", "Low", "Medium"], high_threshold=0.20)
    assert sev == "High" and promoted is True


def test_rag_consensus_conflict_kpis_and_enrichment():
    cases = [
        {"Cause": "Blocked Chute", "similarity": 0.72},
        {"Cause": "Blocked Chute", "similarity": 0.65},
        {"Cause": "other", "similarity": 0.80},
    ]
    rag = infer_specific_cause_from_rag(cases)
    assert rag["specific_cause"] == "Blocked Chute"

    bundle = _mini_bundle()
    conflict = detect_ml_rag_conflict(
        {"cause_family": "Instrumentation", "all_proba": {"Instrumentation": 0.41, "Process / Material": 0.49}},
        cases,
        bundle.taxonomy_map,
    )
    assert conflict["has_conflict"] is True and conflict["severity"] == "warning"

    res = equipment_kpis(bundle, "EX1")
    assert res["found"] is True and res["failures"] == 3
    assert equipment_kpis(bundle, "MISSING_999")["found"] is False
    assert search_equipment(bundle, "ROUE")["results"] == ["ROUE PELL 120G-RP-01"]

    le = LabelEncoder().fit(["Handling", "Flotation", "Unknown"])
    assert safe_encode(le, "handling") == safe_encode(le, "Handling")
    enriched = enrich_metadata_from_equipment(bundle, equipment="CONVOYEUR EXTRACTEUR 210A-BF-01 EX1", area="")
    assert enriched["area"] == "Handling"
