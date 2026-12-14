# Maintenance AI — Industrial Decision-Support & RCA Platform (v3.0)

An end-to-end AI decision-support and Root Cause Analysis (RCA) platform for a phosphate processing plant. From a technician's free-text incident description (French or English), the system:

- Predicts the probable root cause via a **3-level leak-free Late Fusion hierarchical pipeline** (Level 1 Cause Family -> Level 2 L1-Consistent Failure Mechanism -> Level 3 Hybrid RAG Specific Cause)
- Cross-checks **ML vs. RAG** to detect sensor false trips masquerading as physical blockages
- Estimates **unplanned repair duration** (`log1p` Late Fusion) and **severity** (Late Fusion + High-recall threshold)
- Retrieves **similar historical incidents** via **Hybrid FAISS (`intfloat/multilingual-e5-base`) + TF-IDF lexical search** (filtering out planned multi-task shutdown logs and boosting matching equipment/area + field-verified cases)
- Supports **instant zero-wait RAG learning** on technician feedback confirmations (immediately indexed in FAISS + TF-IDF) alongside offline Late Fusion retraining
- Computes equipment **reliability KPIs** (MTTR, MTBF, Availability) and **fast hybrid SHAP attributions**
- Serves a **Streamlit web dashboard** and an **OpenClaw WhatsApp RCA agent** (Docker-ready via `docker-compose.yml`)

---

## Architecture

```text
           Unified Master Notebook (notebooks/maintenance_pipeline.ipynb)
   Data Eng -> EDA -> E5-base Embeddings & FAISS -> Taxonomy -> Late Fusion Models
                                      |
                                      v
                 Artifacts (artifacts/{models,encoders,rag,metadata})
                         + config/taxonomy.json
                                      |
                                      v
                 Modular FastAPI Backend (src/api/main.py) :8000
         Late Fusion ML | Hybrid FAISS+TF-IDF RAG | Instant Feedback | Fast SHAP
                    +-----------------+------------------+
                    |                                    |
                    v                                    v
         Streamlit Dashboard                    OpenClaw Agent
        (app/streamlit_app.py)          (openclaw/skills/maintenance/SKILL.md)
             Port 8501                                   |
                                                         v
                                                     WhatsApp
```

---

## Project Structure

```text
maintenance-ai/
├── config/
│   └── taxonomy.json                     # Domain taxonomy (cause -> family -> mechanism, 0 unmapped)
├── data/
│   ├── raw/arret2.xlsx                   # Raw plant downtime dataset (gitignored)
│   └── processed/
│       ├── df_ml.parquet                 # Clean, reset-indexed dataset (gitignored)
│       └── pseudo_labeled_audit.csv      # High-precision pseudo-label audit table
├── artifacts/                            # Generated ML/RAG binaries (gitignored)
│   ├── models/                           # LateFusion clf_family, clf_mechanism, clf_severity, reg_duration
│   ├── encoders/                         # label_encoders (incl. Month/Weekday), le_family, le_mechanism, le_severity
│   ├── rag/                              # maintenance_faiss.index, embeddings.npy (768-dim E5-base)
│   ├── metadata/model_metadata.json      # Active thresholds, blend alphas, ablation & validation metrics
│   └── feedback/feedback_log.jsonl       # Technician field confirmations (replayed into RAG at startup)
├── notebooks/
│   ├── maintenance_pipeline.ipynb        # Single reproducible v3.0 master notebook
│   └── experiments/                      # Archived exploratory notebooks (DistilBERT, Multi-Task NN)
├── src/
│   ├── config.py                         # Centralized paths, env vars, default thresholds
│   ├── api/
│   │   ├── main.py                       # FastAPI routes (v3.0)
│   │   └── schemas.py                    # Pydantic request models (incl. optional include_shap)
│   └── services/
│       ├── models.py                     # LateFusionClassifier & LateFusionDurationRegressor
│       ├── loader.py                     # Startup bundle, TF-IDF builder, instant feedback RAG ingestion
│       ├── features.py                   # Leak-free report-time features + E5 query/passage prefixing
│       ├── predictor.py                  # Hierarchical L1/L2 (L1->L2 taxonomy masking) + Duration + Severity
│       ├── rag.py                        # Hybrid FAISS+TF-IDF search, planned-shutdown filter, equipment resolution, ML/RAG conflict check
│       ├── kpis.py                       # 5-level fuzzy matching + MTTR/MTBF/Availability
│       └── explain.py                    # Fast Hybrid SHAP (8-feature TreeExplainer + exact linear text attribution)
├── app/
│   └── streamlit_app.py                  # Dashboard (Hierarchical RCA + Conflict Alert + Field Feedback Form)
├── scripts/
│   ├── evaluate_system.py                # Automated holdout benchmark -> docs/evaluation_report.md + PNG
│   └── retrain_from_feedback.py          # Offline Late Fusion feedback-weighted retraining
├── docs/
│   ├── evaluation_report.md              # Verified holdout evaluation report
│   └── evaluation_summary.png            # Benchmark summary chart
├── .github/workflows/ci.yml              # GitHub Actions CI running pytest on push/PR
├── tests/
│   ├── test_services.py                  # Unit tests (Late Fusion, masking, Hybrid RAG, conflict, KPIs)
│   └── test_api.py                       # FastAPI TestClient contract & instant feedback tests
├── openclaw/                             # Versioned mirror of ~/.openclaw agent configuration
│   ├── skills/maintenance/SKILL.md       # Single-call Docker-sandbox WhatsApp RCA workflow
│   └── workspace/                        # Agent persona & equipment memory templates
├── Dockerfile
├── docker-compose.yml                    # One-command API + Dashboard deployment
├── .dockerignore
├── .env.example
├── requirements.txt
└── README.md
```

---

## Verified v3.0 Leak-Free Results

All production models use **8 leak-free report-time features** (`Equipement Name`, `Equipment Type`, `AREA`, `Departement`, `Month`, `Weekday`, `Hour`, `Equipment_Failure_Freq`) + **768-dim `intfloat/multilingual-e5-base` embeddings**, fused via **CV-tuned Late Fusion (`LateFusionClassifier` / `LateFusionDurationRegressor`)**.

### Level 1 Ablation Proof (Why Late Fusion Beats Both Modalities & Early Fusion)

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|
| Structured Metadata Only (`RandomForest`, 8 features) | 0.734 | 0.737 | 0.632 |
| Text Embeddings Only (`LogisticRegression`, E5-base) | 0.744 | 0.752 | 0.692 |
| Early Fusion (`Single RandomForest`, 776 dims) | 0.754 | 0.736 | 0.646 |
| **Late Fusion (`LateFusionClassifier`, alpha=0.65)** | **0.808** | **0.812** | **0.765** |

### Full Production Pipeline Metrics (v2.0 -> v3.0)

> Full holdout benchmark (including per-family F1, leave-one-out RAG Recall@5, ML/RAG conflict rescue rate, and CPU latency) is available in [docs/evaluation_report.md](docs/evaluation_report.md) (regenerable via `python scripts/evaluate_system.py`).

| Component | Architecture / Rules | Accuracy | Weighted F1 | Macro F1 | Other |
|---|---|---:|---:|---:|---|
| **Level 1 — Cause Family** | `LateFusionClassifier` (5 families `>=30`, `alpha=0.65`) | **0.808** *(+6.9 pts)* | **0.812** *(+9.1 pts)* | **0.765** *(+16.2 pts)* | 0 unmapped causes |
| **Level 2 — Failure Mechanism** | `LateFusionClassifier` + **L1->L2 taxonomy masking** (13 classes) | **0.732** *(+7.7 pts)* | **0.721** *(+8.4 pts)* | **0.696** *(+11.3 pts)* | Zero cross-family contradictions |
| **Level 3 — Specific Root Cause** | Hybrid FAISS + TF-IDF RAG consensus (`sim >= 0.50`, `>=2` cases) | — | — | — | Excludes planned shutdowns; instant feedback learning |
| **Duration (Unplanned)** | `LateFusionDurationRegressor` (`log1p`, `alpha=0.45`) | — | — | — | **MAE 0.981 hr** (unplanned breakdowns only) |
| **Severity (Unplanned)** | `LateFusionClassifier` (`alpha=0.35`, `high_threshold=0.30`) | — | **0.753** *(+4.2 pts)* | **0.512** *(+6.5 pts)* | **High Recall 0.412** *(+15.1 pts)* |

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Server status, embedding model, FAISS size, feedback count, hybrid RAG flag |
| `/metadata` | GET | Active model metadata, blend weights, thresholds, ablation & validation metrics |
| `/full-report` | POST | **Primary endpoint** — Hybrid RAG, equipment resolution, metadata enrichment, 3-level hierarchical ML (L1->L2 masked), ML/RAG conflict check, duration/severity, KPIs, optional fast SHAP (`include_shap`) |
| `/predict` | POST | Standalone hierarchical Level 1/2 + duration + severity prediction |
| `/retrieve` | POST | Top-K Hybrid FAISS + TF-IDF similar incidents (excluding planned shutdowns by default) |
| `/kpis` | POST | Equipment MTTR, MTBF, availability, failure count (5-level fuzzy match) |
| `/shap` | POST | Fast Hybrid SHAP attributions for `clf_family` |
| `/equipment/search` | GET | Equipment autocomplete search |
| `/feedback` | POST | Logs technician confirmation to `feedback_log.jsonl` **and immediately indexes it into the live RAG store** |

---

## Installation & Running

### Option A — Local Python `.venv`
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env

# Run master notebook to regenerate artifacts/
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=maintenance-ai-venv notebooks\maintenance_pipeline.ipynb

# Start FastAPI (bound to 0.0.0.0 so Docker/OpenClaw can reach host.docker.internal:8000)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Start Streamlit dashboard (Terminal 2)
streamlit run app/streamlit_app.py

# Run automated tests
pytest -v

# Offline Late Fusion retraining once >= 10 mapped field feedback confirmations exist
python scripts/retrain_from_feedback.py
```

### Option B — Docker Compose (API + Streamlit Dashboard)
```powershell
docker compose up --build
# FastAPI:   http://localhost:8000/docs
# Streamlit: http://localhost:8501
```

### OpenClaw WhatsApp Setup
Copy `openclaw/skills/maintenance/SKILL.md` into `~/.openclaw/skills/maintenance/SKILL.md`. The skill calls `http://host.docker.internal:8000/full-report` with `"include_shap": false` for fast WhatsApp responses.
