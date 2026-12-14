import faiss
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import LabelEncoder

from src import config
from src.api.main import app
from src.services.loader import (
    ArtifactBundle,
    build_family_to_mechanisms,
    build_tfidf_index,
    set_bundle,
)
from src.services.models import LateFusionClassifier, LateFusionDurationRegressor


class _DummyEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=(384,)).astype(np.float32)
            if normalize_embeddings:
                v /= np.linalg.norm(v)
            out.append(v)
        return np.vstack(out)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n_rows = 45
    X_struct = rng.integers(0, 3, size=(n_rows, 8)).astype(np.float32)
    emb = rng.normal(size=(n_rows, 384)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    X = np.hstack([X_struct, emb])

    families = ["Electrical", "Instrumentation", "Mechanical", "Operational", "Process / Material"]
    mechs = [
        "Electrical fault",
        "False trip / Interlock",
        "Belt / Conveyor issue",
        "Planned maintenance",
        "Chute / Flow blockage",
    ]
    sevs = ["High", "Low", "Medium"]

    le_fam = LabelEncoder().fit(families)
    le_mech = LabelEncoder().fit(mechs)
    le_sev = LabelEncoder().fit(sevs)

    y_fam = np.tile(np.arange(len(families)), n_rows // len(families))
    y_mech = np.tile(np.arange(len(mechs)), n_rows // len(mechs))
    y_sev = np.tile(np.arange(len(sevs)), n_rows // len(sevs))
    y_dur = rng.uniform(0.2, 6.0, size=n_rows)

    clf_family = LateFusionClassifier(n_struct=8, rf_n_estimators=15, random_state=42).fit(X, y_fam)
    clf_mechanism = LateFusionClassifier(n_struct=8, rf_n_estimators=15, random_state=42).fit(X, y_mech)
    clf_severity = LateFusionClassifier(n_struct=8, rf_n_estimators=15, random_state=42).fit(X, y_sev)
    reg_duration = LateFusionDurationRegressor(n_struct=8, random_state=42).fit(X, y_dur)

    index = faiss.IndexFlatIP(384)
    index.add(emb)

    df = pd.DataFrame(
        {
            "Equipement Name": ["CONVOYEUR EX1"] * n_rows,
            "Equipment Type": ["Conveyor"] * n_rows,
            "AREA": ["Handling"] * n_rows,
            "Departement": ["Mécanique"] * n_rows,
            "Description": [f"Chute blockage case {i} on EX1" for i in range(n_rows)],
            "Cause": ["Blocked Chute"] * n_rows,
            "Cause_Family": ["Process / Material"] * n_rows,
            "Cause_Mechanism": ["Chute / Flow blockage"] * n_rows,
            "Action": ["Cleaned chute"] * n_rows,
            "Repair_Time_hr": y_dur,
            "MTBF_hr": [24.0] * n_rows,
            "Is_Planned_Shutdown": [False] * n_rows,
            "From_Feedback": [False] * n_rows,
        }
    )

    cat_encoders = {
        "Equipement Name": LabelEncoder().fit(["CONVOYEUR EX1", "Unknown"]),
        "Equipment Type": LabelEncoder().fit(["Conveyor", "Unknown"]),
        "AREA": LabelEncoder().fit(["Handling", "Unknown"]),
        "Departement": LabelEncoder().fit(["Mécanique", "Unknown"]),
        "Month": LabelEncoder().fit(["January", "December", "Unknown"]),
        "Weekday": LabelEncoder().fit(["Monday", "Unknown"]),
    }
    tax = {
        "Electrical Failure": {"family": "Electrical", "mechanism": "Electrical fault"},
        "Instrument False Trip": {"family": "Instrumentation", "mechanism": "False trip / Interlock"},
        "Belt Drift": {"family": "Mechanical", "mechanism": "Belt / Conveyor issue"},
        "Scheduled Maintenance": {"family": "Operational", "mechanism": "Planned maintenance"},
        "Blocked Chute": {"family": "Process / Material", "mechanism": "Chute / Flow blockage"},
    }
    vec, mat = build_tfidf_index(df)

    bundle = ArtifactBundle(
        clf_family=clf_family,
        clf_mechanism=clf_mechanism,
        reg_duration=reg_duration,
        clf_severity=clf_severity,
        le_family=le_fam,
        le_mechanism=le_mech,
        le_severity=le_sev,
        cat_encoders=cat_encoders,
        faiss_index=index,
        df_ml=df,
        embed_model=_DummyEmbedder(),
        taxonomy_map=tax,
        metadata={
            "version": "3.0.0-test",
            "n_embed": 384,
            "family": {"threshold_margin": 0.15},
            "severity": {"high_threshold": 0.20},
        },
        embedding_model_name="intfloat/multilingual-e5-small",
        equipment_freq_map={"CONVOYEUR EX1": float(n_rows)},
        equipment_meta_map={
            "CONVOYEUR EX1": {
                "Equipment Type": "Conveyor",
                "AREA": "Handling",
                "Departement": "Mécanique",
            }
        },
        family_to_mechanisms=build_family_to_mechanisms(tax),
        tfidf_vectorizer=vec,
        tfidf_matrix=mat,
    )

    set_bundle(bundle)
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path / "feedback_log.jsonl")

    with TestClient(app) as c:
        yield c

    set_bundle(None)


def test_health_and_metadata(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["index_size"] == 45
    assert body["hybrid_rag_enabled"] is True

    m = client.get("/metadata")
    assert m.status_code == 200
    assert m.json()["metadata"]["version"] == "3.0.0-test"


def test_full_report_slim_payload_and_optional_shap(client):
    # With SHAP (Streamlit default)
    r = client.post(
        "/full-report",
        json={"description": "Bourrage goulotte sur EX1", "equipment": "", "include_shap": True},
    )
    assert r.status_code == 200
    data = r.json()
    assert "hierarchical" not in data["prediction"]  # slim non-duplicated payload
    assert "ml_rag_conflict" not in data["prediction"]
    assert data["hierarchical"]["level_2"]["hierarchy_masked"] is True
    assert data["shap"] is not None
    assert "Late Fusion" in data["shap"]["model"]
    assert "Description Text (NLP)" in data["shap"]["feature_names"]

    # Without SHAP (OpenClaw fast mode)
    r2 = client.post(
        "/full-report",
        json={"description": "Bourrage goulotte sur EX1", "equipment": "", "include_shap": False},
    )
    assert r2.status_code == 200
    assert r2.json()["shap"] is None


def test_instant_feedback_rag_learning(client):
    before_size = client.get("/health").json()["index_size"]

    fb = client.post(
        "/feedback",
        json={
            "description": "radar sensor PB99 false low level overflow",
            "equipment": "CONVOYEUR EX1",
            "predicted_family": "Process / Material",
            "confirmed_cause": "Instrument False Trip",
            "confirmed_duration_hr": 0.75,
            "rca_summary": "Recalibrated PB99 radar sensor",
            "source": "whatsapp",
        },
    )
    assert fb.status_code == 200
    res = fb.json()
    assert res["status"] == "recorded"
    assert res["confirmed_family"] == "Instrumentation"
    assert res["indexed_in_rag"] is True
    assert res["is_correction"] is True

    # FAISS index grew immediately by 1 and the feedback case is retrievable immediately!
    after_size = client.get("/health").json()["index_size"]
    assert after_size == before_size + 1

    ret = client.post("/retrieve", json={"description": "radar sensor PB99 false low level overflow", "top_k": 3})
    assert ret.status_code == 200
    assert any(c.get("From_Feedback") is True for c in ret.json())
