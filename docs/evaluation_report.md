# Maintenance AI v3.0 — Automated Holdout Evaluation Report

- **Generated:** `2026-12-14T18:59:36.054169+00:00`
- **Model Version:** `3.0.0-late-fusion` (`intfloat/multilingual-e5-base`)
- **Holdout Split:** 20% stratified (`random_state=42`), leave-one-out RAG (query row excluded)

![Evaluation Benchmark Summary](evaluation_summary.png)

---

## 1. Hierarchical ML Performance (Holdout Test Set)

| Component | Test Samples | Accuracy | Weighted F1 | Macro F1 | Key Property |
|---|---:|---:|---:|---:|---|
| **Level 1 — Cause Family** | 203 | **0.808** | **0.812** | **0.765** | Late Fusion (`alpha=0.65`) |
| **Level 2 — Failure Mechanism** | 194 | **0.732** | **0.721** | **0.696** | L1->L2 consistency: **100.0%** |
| **Duration (Unplanned)** | 465 | — | — | — | **MAE 0.981 hr** (R2 `0.004`) |
| **Severity (Unplanned)** | 465 | — | **0.753** | **0.512** | **High Recall 0.412** (`thr=0.3`) |

### Level 1 Per-Family Breakdown

| Cause Family | F1 Score |
|---|---:|
| Electrical | 0.794 |
| Instrumentation | 0.805 |
| Mechanical | 0.667 |
| Operational | 0.706 |
| Process / Material | 0.851 |

---

## 2. Hybrid RAG & Conflict Safety-Net Evaluation (Leave-One-Out)

| Metric | Result | Notes |
|---|---:|---|
| **Family Recall@5** | **79.3%** | True cause family appears in top-5 retrieved cases |
| **Specific Cause Recall@5** | **61.1%** | Exact plant root cause appears in top-5 retrieved cases |
| **Level 3 Consensus Coverage** | 59.1% | Share of queries where >=2 similar cases agree on exact cause |
| **Level 3 Consensus Precision** | **58.3%** | Exact-cause precision when RAG consensus triggers |
| **Equipment Auto-Resolution (Blind)** | **56.7%** | Exact equipment recovered with equipment hint withheld |
| **Planned-Shutdown / Null Pollution** | **0.0%** | Share of retrieved cases with null description or planned shutdown |
| **ML/RAG Conflict Alert Rate** | 17.7% (36/203) | Cases where ML and RAG disagree on family |
| **ML Error Rate Given Conflict** | **41.7%** | Share of conflict-flagged cases where ML was indeed wrong |
| **RAG Rescue Rate (when ML wrong + conflict)** | **60.0%** | Share of those errors where RAG identified the true family |

---

## 3. End-to-End Inference Latency (CPU)

| Mode | Median (p50) | p95 | Samples |
|---|---:|---:|---:|
| **`/full-report` (`include_shap=False`, OpenClaw/WhatsApp)** | **495.7 ms** | 676.3 ms | 25 |
| **`/full-report` (`include_shap=True`, Streamlit UI)** | **631.1 ms** | 862.7 ms | 25 |
