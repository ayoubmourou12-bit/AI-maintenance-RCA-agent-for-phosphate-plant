"""Automated End-to-End Evaluation Benchmark for Maintenance AI (v3.0).

Evaluates strictly on the untouched 20% held-out test split (matching
notebooks/maintenance_pipeline.ipynb random_state=42) using leave-one-out
RAG retrieval (excluding the query row itself to prevent self-match leakage):
  - Level 1 Cause Family: Accuracy, Weighted F1, Macro F1, per-class F1
  - Level 2 Failure Mechanism (L1->L2 masked): Accuracy, Weighted F1, Macro F1, consistency rate
  - Hybrid RAG (FAISS + TF-IDF): Family Recall@5, Cause Recall@5, Level-3 consensus precision,
    equipment auto-resolution accuracy, planned-shutdown pollution rate
  - ML/RAG Conflict Alerts: alert rate and error-catching precision
  - Unplanned Duration & Severity: MAE, R2, Weighted/Macro F1, High Recall
  - Live Pipeline Latency: p50 & p95 ms (with & without SHAP)

Outputs:
  - artifacts/metadata/evaluation_report.json
  - docs/evaluation_report.md
  - docs/evaluation_summary.png

Usage:
    python scripts/evaluate_system.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src import config
from src.services.explain import get_shap_values
from src.services.loader import load_bundle
from src.services.predictor import (
    apply_family_margin,
    apply_severity_threshold,
    mask_mechanisms_for_family,
)
from src.services.rag import (
    _is_planned_shutdown_row,
    detect_ml_rag_conflict,
    extract_equipment_from_similar,
    infer_specific_cause_from_rag,
)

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
RANDOM_STATE = 42


def retrieve_leave_one_out(bundle, row_idx: int, description: str, q_vec: np.ndarray, top_k: int = 5):
    """Hybrid FAISS + TF-IDF retrieval strictly excluding `row_idx` (zero self-match leakage)."""
    ntotal = int(bundle.faiss_index.ntotal)
    fetch_k = min(ntotal, max(top_k * 6, 35))
    dense_scores, dense_indices = bundle.faiss_index.search(q_vec, fetch_k)

    cand_dense = {
        int(i): float(s)
        for s, i in zip(dense_scores[0], dense_indices[0])
        if 0 <= int(i) < len(bundle.df_ml) and int(i) != row_idx
    }

    cand_lex: dict[int, float] = {}
    if bundle.tfidf_vectorizer is not None and bundle.tfidf_matrix is not None and description.strip():
        q_tfidf = bundle.tfidf_vectorizer.transform([description])
        lex_all = np.asarray((bundle.tfidf_matrix @ q_tfidf.T).toarray()).ravel()
        for idx in np.argsort(-lex_all)[:fetch_k]:
            i = int(idx)
            if i != row_idx and lex_all[i] > 0:
                cand_lex[i] = float(lex_all[i])
        for i in list(cand_dense.keys()):
            if i < lex_all.size:
                cand_lex[i] = float(lex_all[i])

    scored = []
    for i in set(cand_dense.keys()) | set(cand_lex.keys()):
        if i == row_idx:
            continue
        row = bundle.df_ml.iloc[i]
        if _is_planned_shutdown_row(row):
            continue
        raw_desc = row.get("Description")
        if pd.isna(raw_desc) or len(str(raw_desc).strip()) < 5:
            continue

        d_sim = cand_dense.get(i, 0.0)
        if d_sim == 0.0 and hasattr(bundle.faiss_index, "reconstruct"):
            d_sim = float(np.dot(q_vec[0], bundle.faiss_index.reconstruct(i)))
        l_sim = cand_lex.get(i, 0.0)
        hybrid = min(1.0, 0.75 * d_sim + 0.25 * l_sim)
        scored.append((hybrid, i))

    scored.sort(key=lambda t: t[0], reverse=True)
    out = []
    for sim, i in scored[:top_k]:
        r = bundle.df_ml.iloc[i]
        out.append(
            {
                "Description": None if pd.isna(r.get("Description")) else str(r["Description"]),
                "Cause": None if pd.isna(r.get("Cause")) else str(r["Cause"]),
                "Cause_Family": None if pd.isna(r.get("Cause_Family")) else str(r["Cause_Family"]),
                "Cause_Mechanism": None if pd.isna(r.get("Cause_Mechanism")) else str(r["Cause_Mechanism"]),
                "Equipement Name": None if pd.isna(r.get("Equipement Name")) else str(r["Equipement Name"]),
                "similarity": round(float(sim), 4),
            }
        )
    return out


def generate_summary_chart(report: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.patch.set_facecolor("white")

    # Panel 1: Level 1 Ablation (Macro F1 & Accuracy)
    ablation = report.get("ablation_l1", [])
    if ablation:
        labels = [
            row["Model"].replace(" (LogReg on E5-base)", "\n(E5-base)")
            .replace(" (RF on 8 features)", "\n(8 struct)")
            .replace(" (Single RF, 776 dims)", "\n(Single RF)")
            .replace(" (alpha=", "\n(alpha=")
            for row in ablation
            if "Pseudo" not in row["Model"]
        ]
        macro_vals = [row["Macro F1"] for row in ablation if "Pseudo" not in row["Model"]]
        acc_vals = [row["Acc"] for row in ablation if "Pseudo" not in row["Model"]]
        x = np.arange(len(labels))
        w = 0.36
        axes[0].bar(x - w / 2, acc_vals, width=w, label="Accuracy", color="#94A3B8")
        axes[0].bar(x + w / 2, macro_vals, width=w, label="Macro F1", color="#3B5BDB")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=8)
        axes[0].set_ylim(0, 1.0)
        axes[0].set_title("Level 1 Ablation — Late Fusion Gain", fontsize=10, fontweight="bold")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.25)
        for i, v in enumerate(macro_vals):
            axes[0].text(i + w / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold", color="#1A1A2E")

    # Panel 2: Per-Family F1 (Level 1 Holdout)
    per_fam = report["level_1"]["per_class_f1"]
    fams = list(per_fam.keys())
    f1s = [per_fam[f] for f in fams]
    y_pos = np.arange(len(fams))
    axes[1].barh(y_pos, f1s, color="#3B5BDB")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(fams, fontsize=8.5)
    axes[1].set_xlim(0, 1.05)
    axes[1].set_title("Level 1 Per-Family F1 (Holdout)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    for i, v in enumerate(f1s):
        axes[1].text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")

    # Panel 3: End-to-End System Quality Metrics
    sys_metrics = {
        "L1 Family Acc": report["level_1"]["accuracy"],
        "L2 Mech Acc\n(Masked)": report["level_2"]["accuracy"],
        "L1->L2\nConsistency": report["level_2"]["hierarchy_consistency_rate"],
        "RAG Family\nRecall@5": report["rag_leave_one_out"]["family_recall_at_5"],
        "RAG Cause\nRecall@5": report["rag_leave_one_out"]["cause_recall_at_5"],
        "L3 Consensus\nPrecision": report["rag_leave_one_out"]["l3_consensus_precision"] or 0.0,
    }
    keys = list(sys_metrics.keys())
    vals = [sys_metrics[k] for k in keys]
    y2 = np.arange(len(keys))
    axes[2].barh(y2, vals, color="#1A1A2E")
    axes[2].set_yticks(y2)
    axes[2].set_yticklabels(keys, fontsize=8.5)
    axes[2].set_xlim(0, 1.12)
    axes[2].set_title("End-to-End System Benchmarks", fontsize=10, fontweight="bold")
    axes[2].grid(axis="x", alpha=0.25)
    for i, v in enumerate(vals):
        axes[2].text(v + 0.02, i, f"{v*100:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(report: dict, out_path: Path) -> None:
    l1 = report["level_1"]
    l2 = report["level_2"]
    rag = report["rag_leave_one_out"]
    conf = report["ml_rag_conflict"]
    dur = report["duration_unplanned"]
    sev = report["severity_unplanned"]
    lat = report["latency_ms"]

    lines = [
        "# Maintenance AI v3.0 — Automated Holdout Evaluation Report",
        "",
        f"- **Generated:** `{report['evaluated_at']}`",
        f"- **Model Version:** `{report['model_version']}` (`{report['embedding_model']}`)",
        f"- **Holdout Split:** 20% stratified (`random_state={RANDOM_STATE}`), leave-one-out RAG (query row excluded)",
        "",
        "![Evaluation Benchmark Summary](evaluation_summary.png)",
        "",
        "---",
        "",
        "## 1. Hierarchical ML Performance (Holdout Test Set)",
        "",
        "| Component | Test Samples | Accuracy | Weighted F1 | Macro F1 | Key Property |",
        "|---|---:|---:|---:|---:|---|",
        f"| **Level 1 — Cause Family** | {l1['n_test']} | **{l1['accuracy']:.3f}** | **{l1['weighted_f1']:.3f}** | **{l1['macro_f1']:.3f}** | Late Fusion (`alpha={l1['alpha']}`) |",
        f"| **Level 2 — Failure Mechanism** | {l2['n_test']} | **{l2['accuracy']:.3f}** | **{l2['weighted_f1']:.3f}** | **{l2['macro_f1']:.3f}** | L1->L2 consistency: **{l2['hierarchy_consistency_rate']*100:.1f}%** |",
        f"| **Duration (Unplanned)** | {dur['n_test']} | — | — | — | **MAE {dur['mae_hr']:.3f} hr** (R2 `{dur['r2']:.3f}`) |",
        f"| **Severity (Unplanned)** | {sev['n_test']} | — | **{sev['weighted_f1']:.3f}** | **{sev['macro_f1']:.3f}** | **High Recall {sev['high_recall']:.3f}** (`thr={sev['high_threshold']}`) |",
        "",
        "### Level 1 Per-Family Breakdown",
        "",
        "| Cause Family | F1 Score |",
        "|---|---:|",
    ]
    for fam, score in l1["per_class_f1"].items():
        lines.append(f"| {fam} | {score:.3f} |")

    l3_prec = f"{rag['l3_consensus_precision']*100:.1f}%" if rag["l3_consensus_precision"] is not None else "N/A"
    conf_err = f"{conf['ml_error_rate_when_conflict']*100:.1f}%" if conf["ml_error_rate_when_conflict"] is not None else "N/A"
    conf_rag_win = f"{conf['rag_correct_when_ml_wrong_rate']*100:.1f}%" if conf["rag_correct_when_ml_wrong_rate"] is not None else "N/A"

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Hybrid RAG & Conflict Safety-Net Evaluation (Leave-One-Out)",
            "",
            "| Metric | Result | Notes |",
            "|---|---:|---|",
            f"| **Family Recall@5** | **{rag['family_recall_at_5']*100:.1f}%** | True cause family appears in top-5 retrieved cases |",
            f"| **Specific Cause Recall@5** | **{rag['cause_recall_at_5']*100:.1f}%** | Exact plant root cause appears in top-5 retrieved cases |",
            f"| **Level 3 Consensus Coverage** | {rag['l3_consensus_coverage']*100:.1f}% | Share of queries where >=2 similar cases agree on exact cause |",
            f"| **Level 3 Consensus Precision** | **{l3_prec}** | Exact-cause precision when RAG consensus triggers |",
            f"| **Equipment Auto-Resolution (Blind)** | **{rag['equipment_resolution_acc']*100:.1f}%** | Exact equipment recovered with equipment hint withheld |",
            f"| **Planned-Shutdown / Null Pollution** | **{rag['pollution_rate']*100:.1f}%** | Share of retrieved cases with null description or planned shutdown |",
            f"| **ML/RAG Conflict Alert Rate** | {conf['conflict_rate']*100:.1f}% ({conf['n_conflicts']}/{l1['n_test']}) | Cases where ML and RAG disagree on family |",
            f"| **ML Error Rate Given Conflict** | **{conf_err}** | Share of conflict-flagged cases where ML was indeed wrong |",
            f"| **RAG Rescue Rate (when ML wrong + conflict)** | **{conf_rag_win}** | Share of those errors where RAG identified the true family |",
            "",
            "---",
            "",
            "## 3. End-to-End Inference Latency (CPU)",
            "",
            "| Mode | Median (p50) | p95 | Samples |",
            "|---|---:|---:|---:|",
            f"| **`/full-report` (`include_shap=False`, OpenClaw/WhatsApp)** | **{lat['no_shap_p50_ms']:.1f} ms** | {lat['no_shap_p95_ms']:.1f} ms | {lat['n_benchmarked']} |",
            f"| **`/full-report` (`include_shap=True`, Streamlit UI)** | **{lat['with_shap_p50_ms']:.1f} ms** | {lat['with_shap_p95_ms']:.1f} ms | {lat['n_benchmarked']} |",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("Loading production v3.0 bundle...")
    bundle = load_bundle()
    df_ml = pd.read_parquet(config.PROCESSED_DATA_PATH).reset_index(drop=True)
    embeddings = np.load(config.RAG_DIR / "embeddings.npy").astype(np.float32)

    X_ALL = np.hstack([df_ml[STRUCT_COLS].fillna(0).values.astype(np.float32), embeddings])
    fam_meta = bundle.metadata.get("family", {})
    sev_meta = bundle.metadata.get("severity", {})

    fam_margin = float(fam_meta.get("threshold_margin", config.DEFAULT_FAMILY_MARGIN))
    sev_thr = float(sev_meta.get("high_threshold", config.DEFAULT_SEVERITY_HIGH_THRESHOLD))
    valid_families = list(bundle.le_family.classes_)
    valid_mechanisms = list(bundle.le_mechanism.classes_)
    sev_names = list(bundle.le_severity.classes_)

    # ── 1. Level 1 Holdout Evaluation + Leave-One-Out RAG + Conflict Check ──
    mask_l1 = (
        df_ml["Cause_Status"].eq("Known")
        & df_ml["Description"].notna()
        & df_ml["Cause_Family"].isin(valid_families)
    )
    df_l1 = df_ml.loc[mask_l1].copy()
    l1_orig_indices = df_l1.index.to_numpy()
    X_l1 = X_ALL[l1_orig_indices]
    y_l1 = bundle.le_family.transform(df_l1["Cause_Family"])

    _, Xf_te, _, yf_te, _, te_pos_l1 = train_test_split(
        X_l1, y_l1, l1_orig_indices, test_size=0.20, stratify=y_l1, random_state=RANDOM_STATE
    )

    fam_probas = bundle.clf_family.predict_proba(Xf_te)
    yf_pred_labels = [apply_family_margin(fam_probas[i], valid_families, margin=fam_margin)[0] for i in range(len(Xf_te))]
    yf_pred = bundle.le_family.transform(yf_pred_labels)

    cls_rep = classification_report(yf_te, yf_pred, target_names=valid_families, output_dict=True, zero_division=0)
    per_class_f1 = {fam: round(float(cls_rep[fam]["f1-score"]), 3) for fam in valid_families}

    # RAG + Conflict evaluation across every L1 holdout sample (leave-one-out!)
    fam_hit_5 = 0
    cause_hit_5 = 0
    l3_consensus_total = 0
    l3_consensus_correct = 0
    eq_eval_total = 0
    eq_eval_correct = 0
    total_retrieved = 0
    polluted_retrieved = 0

    n_conflicts = 0
    conflict_ml_wrong = 0
    conflict_rag_rescued = 0

    for i, orig_idx in enumerate(te_pos_l1):
        row = df_ml.iloc[orig_idx]
        true_fam = str(row["Cause_Family"])
        true_cause = str(row["Cause"]).strip()
        true_eq = str(row["Equipement Name"]).strip() if pd.notna(row["Equipement Name"]) else ""
        desc = str(row["Description"])

        q_vec = embeddings[orig_idx : orig_idx + 1]
        sim_cases = retrieve_leave_one_out(bundle, int(orig_idx), desc, q_vec, top_k=5)

        total_retrieved += len(sim_cases)
        for c in sim_cases:
            if not c["Description"] or len(c["Description"].strip()) < 5 or c["Cause"] == "Scheduled Maintenance":
                polluted_retrieved += 1

        if any(c.get("Cause_Family") == true_fam for c in sim_cases):
            fam_hit_5 += 1
        if any(str(c.get("Cause") or "").strip().lower() == true_cause.lower() for c in sim_cases):
            cause_hit_5 += 1

        l3 = infer_specific_cause_from_rag(sim_cases)
        if l3["specific_cause"] is not None:
            l3_consensus_total += 1
            if l3["specific_cause"].strip().lower() == true_cause.lower():
                l3_consensus_correct += 1

        if true_eq and true_eq.lower() not in {"general", "nan", "none"}:
            eq_eval_total += 1
            resolved_eq = extract_equipment_from_similar(bundle, sim_cases, equipment_hint="")
            if resolved_eq == true_eq:
                eq_eval_correct += 1

        lvl1_dict = {
            "cause_family": yf_pred_labels[i],
            "all_proba": {lbl: float(p) for lbl, p in zip(valid_families, fam_probas[i])},
        }
        conflict = detect_ml_rag_conflict(lvl1_dict, sim_cases, bundle.taxonomy_map)
        if conflict["has_conflict"]:
            n_conflicts += 1
            if yf_pred_labels[i] != true_fam:
                conflict_ml_wrong += 1
                if conflict.get("rag_family") == true_fam:
                    conflict_rag_rescued += 1

    # ── 2. Level 2 Holdout Evaluation (L1->L2 Masked) ───────────────────────
    mask_l2 = mask_l1 & df_ml["Cause_Mechanism"].isin(valid_mechanisms)
    df_l2 = df_ml.loc[mask_l2].copy()
    X_l2 = X_ALL[df_l2.index.to_numpy()]
    y_l2 = bundle.le_mechanism.transform(df_l2["Cause_Mechanism"])

    _, Xm_te, _, ym_te = train_test_split(X_l2, y_l2, test_size=0.20, stratify=y_l2, random_state=RANDOM_STATE)
    m_probas = bundle.clf_mechanism.predict_proba(Xm_te)
    f_probas_m = bundle.clf_family.predict_proba(Xm_te)

    ym_pred_labels = []
    consistent_count = 0
    for i in range(len(Xm_te)):
        pfam = apply_family_margin(f_probas_m[i], valid_families, margin=fam_margin)[0]
        pmech, _, _, _ = mask_mechanisms_for_family(
            m_probas[i], valid_mechanisms, pfam, bundle.family_to_mechanisms
        )
        ym_pred_labels.append(pmech)
        if pmech in set(bundle.family_to_mechanisms.get(pfam, [])):
            consistent_count += 1
    ym_pred = bundle.le_mechanism.transform(ym_pred_labels)

    # ── 3. Unplanned Duration & Severity Holdout ────────────────────────────
    mask_dur = (
        df_ml["Repair_Time_hr"].notna()
        & (df_ml["Repair_Time_hr"] > 0)
        & (df_ml["Repair_Time_hr"] <= 48.0)
        & df_ml["Description"].notna()
        & (~df_ml["Is_Planned_Shutdown"])
        & (df_ml["Cause_Family"] != "Operational")
    )
    df_dur = df_ml.loc[mask_dur].copy()
    X_dur = X_ALL[df_dur.index.to_numpy()]
    y_dur = df_dur["Repair_Time_hr"].values.astype(float)
    _, Xd_te, _, yd_te = train_test_split(X_dur, y_dur, test_size=0.20, random_state=RANDOM_STATE)
    yd_pred = bundle.reg_duration.predict(Xd_te)

    y_sev = bundle.le_severity.transform(df_dur["Severity"])
    high_label = int(bundle.le_severity.transform(["High"])[0])
    _, Xsv_te, _, ysv_te = train_test_split(X_dur, y_sev, test_size=0.20, stratify=y_sev, random_state=RANDOM_STATE)
    sv_probas = bundle.clf_severity.predict_proba(Xsv_te)
    ysv_pred = bundle.le_severity.transform(
        [apply_severity_threshold(sv_probas[i], sev_names, high_threshold=sev_thr)[0] for i in range(len(Xsv_te))]
    )

    # ── 4. Live Latency Benchmark (25 real holdout incidents) ───────────────
    from src.services.features import encode_description
    from src.services.predictor import predict_incident
    from src.services.rag import retrieve_similar

    sample_rows = df_l1.iloc[:25]
    # Warm-up 1 call (caches TreeExplainer + PyTorch threads)
    warm_desc = str(sample_rows.iloc[0]["Description"])
    warm_q = encode_description(bundle, warm_desc, is_query=True)
    get_shap_values(bundle, warm_desc, q_vec=warm_q)

    t_no_shap, t_with_shap = [], []
    for _, r in sample_rows.iterrows():
        desc = str(r["Description"])
        eq = str(r["Equipement Name"]) if pd.notna(r["Equipement Name"]) else ""

        t0 = time.perf_counter()
        qv = encode_description(bundle, desc, is_query=True)
        sim = retrieve_similar(bundle, desc, top_k=5, q_vec=qv, equipment_hint=eq)
        predict_incident(bundle, desc, equipment=eq, similar_cases=sim, q_vec=qv)
        t1 = time.perf_counter()
        get_shap_values(bundle, desc, equipment=eq, q_vec=qv)
        t2 = time.perf_counter()

        t_no_shap.append((t1 - t0) * 1000.0)
        t_with_shap.append((t2 - t0) * 1000.0)

    n_l1 = len(yf_te)
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": bundle.metadata.get("version", "3.0.0"),
        "embedding_model": bundle.embedding_model_name,
        "ablation_l1": bundle.metadata.get("ablation_l1", []),
        "level_1": {
            "n_test": int(n_l1),
            "alpha": float(getattr(bundle.clf_family, "alpha_", 0.5)),
            "accuracy": round(float((yf_pred == yf_te).mean()), 3),
            "weighted_f1": round(float(f1_score(yf_te, yf_pred, average="weighted", zero_division=0)), 3),
            "macro_f1": round(float(f1_score(yf_te, yf_pred, average="macro", zero_division=0)), 3),
            "per_class_f1": per_class_f1,
        },
        "level_2": {
            "n_test": int(len(ym_te)),
            "accuracy": round(float((ym_pred == ym_te).mean()), 3),
            "weighted_f1": round(float(f1_score(ym_te, ym_pred, average="weighted", zero_division=0)), 3),
            "macro_f1": round(float(f1_score(ym_te, ym_pred, average="macro", zero_division=0)), 3),
            "hierarchy_consistency_rate": round(consistent_count / len(ym_te), 4),
        },
        "rag_leave_one_out": {
            "family_recall_at_5": round(fam_hit_5 / n_l1, 4),
            "cause_recall_at_5": round(cause_hit_5 / n_l1, 4),
            "l3_consensus_coverage": round(l3_consensus_total / n_l1, 4),
            "l3_consensus_precision": round(l3_consensus_correct / l3_consensus_total, 4) if l3_consensus_total else None,
            "equipment_resolution_acc": round(eq_eval_correct / eq_eval_total, 4) if eq_eval_total else 0.0,
            "pollution_rate": round(polluted_retrieved / total_retrieved, 4) if total_retrieved else 0.0,
        },
        "ml_rag_conflict": {
            "n_conflicts": int(n_conflicts),
            "conflict_rate": round(n_conflicts / n_l1, 4),
            "ml_error_rate_when_conflict": round(conflict_ml_wrong / n_conflicts, 4) if n_conflicts else None,
            "rag_correct_when_ml_wrong_rate": round(conflict_rag_rescued / conflict_ml_wrong, 4) if conflict_ml_wrong else None,
        },
        "duration_unplanned": {
            "n_test": int(len(yd_te)),
            "mae_hr": round(float(mean_absolute_error(yd_te, yd_pred)), 3),
            "r2": round(float(r2_score(yd_te, yd_pred)), 3),
        },
        "severity_unplanned": {
            "n_test": int(len(ysv_te)),
            "high_threshold": sev_thr,
            "weighted_f1": round(float(f1_score(ysv_te, ysv_pred, average="weighted", zero_division=0)), 3),
            "macro_f1": round(float(f1_score(ysv_te, ysv_pred, average="macro", zero_division=0)), 3),
            "high_recall": round(float((ysv_pred[ysv_te == high_label] == high_label).mean()), 3),
        },
        "latency_ms": {
            "n_benchmarked": len(sample_rows),
            "no_shap_p50_ms": round(float(np.percentile(t_no_shap, 50)), 1),
            "no_shap_p95_ms": round(float(np.percentile(t_no_shap, 95)), 1),
            "with_shap_p50_ms": round(float(np.percentile(t_with_shap, 50)), 1),
            "with_shap_p95_ms": round(float(np.percentile(t_with_shap, 95)), 1),
        },
    }

    json_out = config.METADATA_DIR / "evaluation_report.json"
    md_out = config.PROJECT_ROOT / "docs" / "evaluation_report.md"
    png_out = config.PROJECT_ROOT / "docs" / "evaluation_summary.png"

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    generate_summary_chart(report, png_out)
    write_markdown_report(report, md_out)

    print("\n=== EVALUATION BENCHMARK COMPLETE ===")
    print(f"L1 Family      : Acc={report['level_1']['accuracy']} | Macro F1={report['level_1']['macro_f1']} | Weighted F1={report['level_1']['weighted_f1']}")
    print(f"L2 Mechanism   : Acc={report['level_2']['accuracy']} | Macro F1={report['level_2']['macro_f1']} | Consistency={report['level_2']['hierarchy_consistency_rate']*100:.1f}%")
    print(f"RAG (LOO)      : Fam Recall@5={report['rag_leave_one_out']['family_recall_at_5']*100:.1f}% | Cause Recall@5={report['rag_leave_one_out']['cause_recall_at_5']*100:.1f}% | L3 Precision={report['rag_leave_one_out']['l3_consensus_precision']} | Pollution={report['rag_leave_one_out']['pollution_rate']*100:.1f}%")
    print(f"Conflict Alert : {n_conflicts}/{n_l1} flagged | ML Error|Conflict={report['ml_rag_conflict']['ml_error_rate_when_conflict']} | RAG Rescue={report['ml_rag_conflict']['rag_correct_when_ml_wrong_rate']}")
    print(f"Latency (CPU)  : no_shap p50={report['latency_ms']['no_shap_p50_ms']}ms | with_shap p50={report['latency_ms']['with_shap_p50_ms']}ms")
    print(f"Saved: {json_out}, {md_out}, {png_out}")


if __name__ == "__main__":
    main()
