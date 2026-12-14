import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TAXONOMY_PATH = PROJECT_ROOT / "config" / "taxonomy.json"

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Maintenance AI — Decision Support",
    page_icon=None,
    layout="wide",
)

# ── Global CSS ────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #F7F8FA;
    color: #1A1A2E;
}

.main-header {
    background: #1A1A2E;
    color: #E8EAF0;
    padding: 24px 32px 20px;
    margin: -1rem -1rem 2rem -1rem;
    border-bottom: 3px solid #3B5BDB;
}
.main-header h1 {
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    margin: 0 0 4px 0;
    color: #FFFFFF;
}
.main-header p {
    font-size: 0.78rem;
    color: #8892A4;
    font-family: 'IBM Plex Mono', monospace;
    margin: 0;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #3B5BDB;
    border-left: 3px solid #3B5BDB;
    padding-left: 8px;
    margin-bottom: 12px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2E6EE;
    border-top: 3px solid #3B5BDB;
    border-radius: 4px;
    padding: 16px 20px;
    height: 100%;
}
.metric-card .label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #6B7490;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}
.metric-card .value {
    font-size: 1.2rem;
    font-weight: 600;
    color: #1A1A2E;
    line-height: 1.25;
}
.metric-card .sub {
    font-size: 0.75rem;
    color: #6B7490;
    margin-top: 4px;
}

.badge-low    { background:#ECFDF3; color:#166534; border:1px solid #BBF7D0; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }
.badge-medium { background:#FFFBEB; color:#92400E; border:1px solid #FDE68A; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }
.badge-high   { background:#FEF2F2; color:#991B1B; border:1px solid #FECACA; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }
.badge-tag    { background:#EEF2FF; color:#3B5BDB; border:1px solid #C7D2FE; padding:1px 8px; border-radius:3px; font-family:'IBM Plex Mono',monospace; font-size:0.7rem; }

.warning-box {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #F59E0B;
    border-radius: 3px;
    padding: 10px 14px;
    font-size: 0.83rem;
    color: #78350F;
    margin: 10px 0;
}
.conflict-box {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-left: 4px solid #DC2626;
    border-radius: 3px;
    padding: 12px 16px;
    font-size: 0.84rem;
    color: #7F1D1D;
    margin: 10px 0;
}
.info-strip {
    background: #FFFFFF;
    border: 1px solid #E2E6EE;
    border-left: 4px solid #3B5BDB;
    border-radius: 4px;
    padding: 10px 16px;
    font-size: 0.82rem;
    color: #1A1A2E;
    margin-bottom: 14px;
}

.case-card {
    background: #FFFFFF;
    border: 1px solid #E2E6EE;
    border-radius: 4px;
    padding: 16px 20px;
    margin-bottom: 10px;
}
.case-card .case-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #3B5BDB;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.case-card .case-sim {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: #6B7490;
    float: right;
}
.case-card .case-desc {
    font-size: 0.9rem;
    color: #1A1A2E;
    margin: 6px 0 4px;
    font-weight: 500;
}
.case-card .case-row {
    font-size: 0.8rem;
    color: #6B7490;
    margin-top: 4px;
}
.case-card .case-row span {
    color: #1A1A2E;
    font-weight: 500;
}

.rec-block {
    background: #FFFFFF;
    border: 1px solid #E2E6EE;
    border-left: 4px solid #1A1A2E;
    border-radius: 4px;
    padding: 20px 24px;
}
.rec-block .rec-row {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 8px 0;
    border-bottom: 1px solid #F0F2F7;
    font-size: 0.85rem;
}
.rec-block .rec-row:last-child { border-bottom: none; }
.rec-block .rec-key {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #6B7490;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    min-width: 120px;
    padding-top: 1px;
}

.kpi-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid #F0F2F7;
    font-size: 0.85rem;
}
.kpi-row:last-child { border-bottom: none; }
.kpi-row .kpi-k {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #6B7490;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.kpi-row .kpi-v {
    font-weight: 600;
    color: #1A1A2E;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E6EE;
}
div[data-testid="stMetric"] { display: none; }
.stButton > button {
    background: #1A1A2E;
    color: #FFFFFF;
    border: none;
    border-radius: 3px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.85rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    padding: 10px 20px;
    width: 100%;
}
.stButton > button:hover { background: #3B5BDB; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300)
def load_known_causes() -> list[str]:
    if TAXONOMY_PATH.exists():
        with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sorted([k for k in data.keys() if k.lower() != "other"])
    return []


# ── Header ────────────────────────────────────────────────────────
st.markdown(
    """
<div class="main-header">
    <h1>Maintenance AI — Decision Support System</h1>
    <p>Hierarchical ML &nbsp;/&nbsp; Multilingual FAISS RAG &nbsp;/&nbsp; Explainable AI &nbsp;/&nbsp; Reliability KPIs</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">New Incident</div>', unsafe_allow_html=True)

    description = st.text_area(
        "Description",
        height=115,
        placeholder="Describe the incident in French or English...",
        label_visibility="collapsed",
    )

    eq_query = st.text_input("Equipment name (optional)", placeholder="Type to search or leave blank...")

    if eq_query and len(eq_query) >= 2:
        try:
            r_search = requests.get(
                f"{API}/equipment/search",
                params={"q": eq_query, "limit": 8},
                timeout=3,
            )
            suggestions = r_search.json().get("results", [])
        except Exception:
            suggestions = []

        if suggestions:
            equipment = st.selectbox(
                "Select equipment",
                options=[""] + suggestions,
                format_func=lambda x: x if x else "— select or keep raw input —",
                label_visibility="collapsed",
            ) or eq_query
        else:
            equipment = eq_query
            st.caption("No exact match — auto-resolution will assist.")
    else:
        equipment = eq_query

    equipment_type = st.text_input("Equipment type", placeholder="Mechanical / Electrical...")
    area = st.text_input("Area", placeholder="Crushing / Flotation / Handling...")
    department = st.text_input("Department", placeholder="Mécanique / Electrique / Process...")

    analyze = st.button("Analyze Incident", type="primary", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Quick Equipment KPIs</div>', unsafe_allow_html=True)
    kpi_equipment = st.text_input(
        "Equipment name for KPIs",
        placeholder="Exact or partial equipment name",
        label_visibility="collapsed",
    )
    kpi_btn = st.button("Get KPIs", use_container_width=True)

# ── Sidebar KPI panel ─────────────────────────────────────────────
if kpi_btn and kpi_equipment:
    try:
        r = requests.post(f"{API}/kpis", json={"equipment_name": kpi_equipment}, timeout=10)
        if r.status_code == 200:
            k = r.json()
            st.sidebar.markdown(
                f"""
                <div style="margin-top:12px">
                    <div class="kpi-row"><span class="kpi-k">Matched</span><span class="kpi-v">{", ".join(k.get("matched_as", [])[:2])}</span></div>
                    <div class="kpi-row"><span class="kpi-k">MTTR</span><span class="kpi-v">{k["mttr_hr"]} hr</span></div>
                    <div class="kpi-row"><span class="kpi-k">MTBF</span><span class="kpi-v">{k["mtbf_hr"]} hr</span></div>
                    <div class="kpi-row"><span class="kpi-k">Availability</span><span class="kpi-v">{k["availability_pct"]} %</span></div>
                    <div class="kpi-row"><span class="kpi-k">Total failures</span><span class="kpi-v">{k["failures"]}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.error("Equipment not found.")
    except requests.RequestException as exc:
        st.sidebar.error(f"API unreachable: {exc}")

# ── Run Analysis ──────────────────────────────────────────────────
if analyze:
    if not description.strip():
        st.warning("Enter a maintenance description to continue.")
        st.stop()

    with st.spinner("Running hierarchical ML, FAISS RAG, KPIs, and SHAP..."):
        try:
            r = requests.post(
                f"{API}/full-report",
                json={
                    "description": description.strip(),
                    "equipment": equipment.strip(),
                    "equipment_type": equipment_type.strip(),
                    "area": area.strip(),
                    "department": department.strip(),
                },
                timeout=30,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach API at {API}: {exc}")
            st.stop()

    if r.status_code != 200:
        st.error(f"API returned {r.status_code}: {r.text}")
        st.stop()

    st.session_state["last_report"] = r.json()
    st.session_state["last_inputs"] = {
        "description": description.strip(),
        "equipment": equipment.strip(),
        "area": area.strip(),
    }

# ── Render Report ─────────────────────────────────────────────────
if "last_report" in st.session_state:
    data = st.session_state["last_report"]
    last_in = st.session_state["last_inputs"]

    pred = data["prediction"]
    hier = data["hierarchical"]
    lvl1 = hier["level_1"]
    lvl2 = hier["level_2"]
    lvl3 = hier["level_3"]
    conflict = data.get("ml_rag_conflict") or {}
    sim = data.get("similar_cases") or []
    kpis = data.get("kpis") or {}
    shap_data = data.get("shap") or {}
    resolved_eq = data.get("resolved_equipment") or ""
    resolved_meta = data.get("resolved_metadata") or {}
    candidates = data.get("equipment_candidates") or []

    # ── Resolved Equipment Context Strip ──────────────────────────
    if resolved_eq:
        meta_parts = [f"<strong>Resolved Equipment:</strong> {resolved_eq}"]
        if resolved_meta.get("area"):
            meta_parts.append(f"<strong>Area:</strong> {resolved_meta['area']}")
        if resolved_meta.get("equipment_type"):
            meta_parts.append(f"<strong>Type:</strong> {resolved_meta['equipment_type']}")
        if resolved_meta.get("department"):
            meta_parts.append(f"<strong>Dept:</strong> {resolved_meta['department']}")
        if len(candidates) > 1:
            alt = ", ".join(f"{c['equipment']} ({c['avg_sim']*100:.0f}%)" for c in candidates[1:3])
            meta_parts.append(f"<span style='color:#6B7490'>Other candidates: {alt}</span>")
        st.markdown(
            f'<div class="info-strip">{" &nbsp;&nbsp;|&nbsp;&nbsp; ".join(meta_parts)}</div>',
            unsafe_allow_html=True,
        )

    # ── Section 1 — 3-Level Hierarchical Diagnosis & Estimates ────
    st.markdown(
        '<div class="section-label">Hierarchical Diagnosis & Impact Estimate</div>',
        unsafe_allow_html=True,
    )

    fam_conf_pct = round(lvl1.get("confidence", 0.0) * 100, 1)
    mech_conf_pct = round(lvl2.get("confidence", 0.0) * 100, 1)

    if lvl3.get("specific_cause"):
        l3_val = lvl3["specific_cause"]
        l3_sub = f"RAG consensus: {lvl3.get('evidence', '')}"
    elif lvl3.get("candidates"):
        top_cand = next(iter(lvl3["candidates"].keys()))
        l3_val = f"Candidate: {top_cand}"
        l3_sub = "No strict RAG consensus — review similar cases"
    else:
        l3_val = "Undetermined"
        l3_sub = "Insufficient historical similarity (<50%)"

    sev = pred["severity"]
    sev_badge = f'<span class="badge-{sev.lower()}">{sev}</span>'
    sev_sub = (
        "Promoted via High-recall threshold"
        if pred.get("high_threshold_applied")
        else "Leak-free severity model"
    )
    fam_sub = f"Confidence: {fam_conf_pct}%"
    if lvl1.get("margin_rule_applied"):
        fam_sub += " (Instrumentation margin rule)"

    mech_sub = f"Confidence: {mech_conf_pct}%"
    if lvl2.get("hierarchy_masked"):
        mech_sub += " (L1-consistent)"

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Level 1 — Cause Family", lvl1["cause_family"], fam_sub),
        (c2, "Level 2 — Mechanism", lvl2["failure_mechanism"], mech_sub),
        (c3, "Level 3 — Specific (RAG)", l3_val, l3_sub),
        (c4, "Estimated Duration", f"{pred['duration_hr']} hr", "Unplanned breakdown model"),
        (c5, "Severity", sev_badge, sev_sub),
    ]
    for col, label, val, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value">{val}</div>
                    <div class="sub">{sub}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    if conflict.get("has_conflict") and conflict.get("message"):
        css_cls = "conflict-box" if conflict.get("severity") == "warning" else "warning-box"
        st.markdown(
            f'<div class="{css_cls}"><strong>ML / RAG Cross-Check:</strong> {conflict["message"]}</div>',
            unsafe_allow_html=True,
        )

    if pred.get("warning"):
        st.markdown(
            f'<div class="warning-box">{pred["warning"]}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 2 — Probability Distributions + SHAP ──────────────
    col_prob, col_shap = st.columns(2)

    with col_prob:
        st.markdown(
            '<div class="section-label">Hierarchical Probability Distribution</div>',
            unsafe_allow_html=True,
        )
        tab_fam, tab_mech = st.tabs(["Level 1 — Family", "Level 2 — Mechanism"])

        with tab_fam:
            fam_df = pd.DataFrame(
                list(lvl1["all_proba"].items()), columns=["Family", "Probability"]
            ).sort_values("Probability", ascending=True)
            fig_f = px.bar(
                fam_df,
                x="Probability",
                y="Family",
                orientation="h",
                color="Probability",
                color_continuous_scale=[[0, "#E8EAF0"], [1, "#3B5BDB"]],
            )
            fig_f.update_layout(
                height=310,
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=0, r=10, t=10, b=10),
                font=dict(family="IBM Plex Sans", size=11, color="#1A1A2E"),
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#F0F2F7", title="", range=[0, 1]),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_f, use_container_width=True)

        with tab_mech:
            mech_df = (
                pd.DataFrame(
                    list(lvl2["all_proba"].items()), columns=["Mechanism", "Probability"]
                )
                .sort_values("Probability", ascending=True)
                .tail(10)
            )
            fig_m = px.bar(
                mech_df,
                x="Probability",
                y="Mechanism",
                orientation="h",
                color="Probability",
                color_continuous_scale=[[0, "#E8EAF0"], [1, "#3B5BDB"]],
            )
            fig_m.update_layout(
                height=310,
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=0, r=10, t=10, b=10),
                font=dict(family="IBM Plex Sans", size=11, color="#1A1A2E"),
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#F0F2F7", title=""),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_m, use_container_width=True)

    with col_shap:
        st.markdown(
            '<div class="section-label">Feature Importance (SHAP — Level 1 Family)</div>',
            unsafe_allow_html=True,
        )
        shap_vals_clean = [float(v) for v in shap_data.get("shap_values", [])]
        shap_df = pd.DataFrame(
            {
                "Feature": shap_data.get("feature_names", []),
                "SHAP Value": shap_vals_clean,
            }
        ).sort_values("SHAP Value", key=lambda s: s.abs(), ascending=True)

        fig2 = px.bar(
            shap_df,
            x="SHAP Value",
            y="Feature",
            orientation="h",
            color="SHAP Value",
            color_continuous_scale=[[0, "#EF4444"], [0.5, "#F0F2F7"], [1, "#3B5BDB"]],
            title=f"Explaining predicted family: {shap_data.get('predicted_class', '—')}",
        )
        fig2.update_layout(
            height=360,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=0, r=10, t=36, b=10),
            font=dict(family="IBM Plex Sans", size=11, color="#1A1A2E"),
            coloraxis_showscale=False,
            title_font=dict(size=11, color="#6B7490"),
            xaxis=dict(gridcolor="#F0F2F7", title=""),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Section 3 — Equipment Reliability ─────────────────────────
    st.markdown('<div class="section-label">Equipment Reliability</div>', unsafe_allow_html=True)

    if kpis.get("found"):
        k1, k2, k3, k4 = st.columns(4)
        for col, label, val in [
            (k1, "MTTR", f"{kpis['mttr_hr']} hr"),
            (k2, "MTBF", f"{kpis['mtbf_hr']} hr"),
            (k3, "Availability", f"{kpis['availability_pct']} %"),
            (k4, "Total failures", str(kpis["failures"])),
        ]:
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="label">{label}</div>
                        <div class="value">{val}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        if kpis.get("last_5_causes"):
            st.markdown(
                f'<p style="font-size:0.78rem;color:#6B7490;margin-top:8px;font-family:IBM Plex Mono,monospace;">'
                f'Last 5 causes &nbsp;—&nbsp; '
                + " &nbsp;/&nbsp; ".join(kpis["last_5_causes"])
                + "</p>",
                unsafe_allow_html=True,
            )
    else:
        msg = kpis.get("info") or kpis.get("error") or "Equipment name not matched in database."
        st.markdown(
            f'<p style="font-size:0.85rem;color:#6B7490;">No KPI data — {msg}</p>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 4 — Similar Historical Cases ──────────────────────
    st.markdown('<div class="section-label">Similar Historical Cases (FAISS RAG)</div>', unsafe_allow_html=True)

    if sim:
        for i, case in enumerate(sim, 1):
            sim_pct = round(float(case.get("similarity", 0)) * 100, 1)
            cause = case.get("Cause") or "—"
            fam = case.get("Cause_Family") or ""
            mech = case.get("Cause_Mechanism") or ""
            action = case.get("Action") or "No action recorded"
            eq_name = case.get("Equipement Name") or "—"
            dept = case.get("Departement") or "—"
            duration = case.get("Repair_Time_hr")
            dur_txt = f"{duration} hr" if duration is not None else "—"
            desc = case.get("Description") or "—"
            tag_html = f' &nbsp;<span class="badge-tag">{fam} / {mech}</span>' if fam and fam not in ("Missing", "Unknown") else ""
            if case.get("From_Feedback"):
                tag_html += ' &nbsp;<span class="badge-low">Field Verified</span>'

            st.markdown(
                f"""
                <div class="case-card">
                    <span class="case-num">Case {i:02d}</span>{tag_html}
                    <span class="case-sim">Similarity: {sim_pct}%</span>
                    <div style="clear:both"></div>
                    <div class="case-desc">{desc}</div>
                    <div class="case-row">Cause &nbsp;<span>{cause}</span></div>
                    <div class="case-row">Action &nbsp;<span>{action}</span></div>
                    <div class="case-row">Duration &nbsp;<span>{dur_txt}</span> &nbsp;&nbsp; Equipment &nbsp;<span>{eq_name}</span> &nbsp;&nbsp; Dept &nbsp;<span>{dept}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<p style="font-size:0.85rem;color:#6B7490;">No similar cases found in the database.</p>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 5 — Maintenance Recommendation ────────────────────
    st.markdown('<div class="section-label">Maintenance Recommendation</div>', unsafe_allow_html=True)

    actions = [c.get("Action", "") for c in sim if c.get("Action")]
    actions_text = (
        "<br>".join(f"&nbsp;&nbsp;{a}" for a in actions[:3])
        if actions
        else "No historical actions recorded — follow standard inspection sequence for predicted mechanism."
    )
    rel_text = (
        f"MTTR {kpis['mttr_hr']} hr &nbsp;/&nbsp; MTBF {kpis['mtbf_hr']} hr &nbsp;/&nbsp; Availability {kpis['availability_pct']}%"
        if kpis.get("found")
        else "No historical KPI baseline available"
    )

    st.markdown(
        f"""
    <div class="rec-block">
        <div class="rec-row">
            <span class="rec-key">Diagnosis</span>
            <span><strong>{lvl1['cause_family']}</strong> &rarr; <strong>{lvl2['failure_mechanism']}</strong>
            (Specific RAG: <strong>{l3_val}</strong>) — based on leak-free hierarchical ML and {len(sim)} similar case(s).</span>
        </div>
        <div class="rec-row">
            <span class="rec-key">Estimate</span>
            <span>~{pred['duration_hr']} hours repair time &nbsp;&nbsp; {sev_badge}</span>
        </div>
        <div class="rec-row">
            <span class="rec-key">Actions</span>
            <span>{actions_text}</span>
        </div>
        <div class="rec-row">
            <span class="rec-key">Reliability</span>
            <span>{rel_text}</span>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 6 — Technician Field Feedback Loop ────────────────
    st.markdown(
        '<div class="section-label">Technician Field Feedback (Continuous Improvement)</div>',
        unsafe_allow_html=True,
    )
    known_causes = load_known_causes()

    with st.form("feedback_form"):
        fb_c1, fb_c2, fb_c3 = st.columns([2, 1, 1])
        with fb_c1:
            selected_cause = st.selectbox(
                "Confirmed root cause (from taxonomy)",
                options=["— custom cause below —"] + known_causes,
            )
            custom_cause = st.text_input(
                "Or enter custom confirmed cause",
                placeholder="e.g., High Level False Trip",
            )
        with fb_c2:
            fb_duration = st.number_input(
                "Actual repair time (hr, 0 = unknown)",
                min_value=0.0,
                max_value=240.0,
                value=0.0,
                step=0.25,
            )
        with fb_c3:
            fb_severity = st.selectbox(
                "Confirmed severity",
                options=["", "Low", "Medium", "High"],
            )

        fb_summary = st.text_input("Short RCA / corrective action summary (optional)")
        submitted = st.form_submit_button("Submit Field Confirmation")

    if submitted:
        confirmed = custom_cause.strip() if custom_cause.strip() else (
            "" if selected_cause.startswith("—") else selected_cause
        )
        if not confirmed:
            st.warning("Please select or enter the confirmed root cause.")
        else:
            payload = {
                "description": last_in["description"],
                "equipment": resolved_eq or last_in["equipment"],
                "area": resolved_meta.get("area") or last_in["area"],
                "predicted_family": lvl1["cause_family"],
                "predicted_mechanism": lvl2["failure_mechanism"],
                "predicted_cause": lvl3.get("specific_cause") or lvl2["failure_mechanism"],
                "confirmed_cause": confirmed,
                "confirmed_duration_hr": fb_duration if fb_duration > 0 else None,
                "confirmed_severity": fb_severity or None,
                "rca_summary": fb_summary.strip() or None,
                "source": "streamlit",
            }
            try:
                resp = requests.post(f"{API}/feedback", json=payload, timeout=10)
                if resp.status_code == 200:
                    res = resp.json()
                    rag_note = " | immediately indexed in RAG" if res.get("indexed_in_rag") else ""
                    st.success(
                        f"Feedback recorded (total confirmations: {res['total_feedback']} | "
                        f"mapped family: {res.get('confirmed_family') or 'Unmapped'}{rag_note})."
                    )
                else:
                    st.error(f"Failed to submit feedback: {resp.status_code} {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Could not submit feedback: {exc}")
