import streamlit as st
import requests
import plotly.express as px
import pandas as pd

API = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Maintenance AI — Decision Support",
    page_icon=None,
    layout="wide"
)

# ── Global CSS — clean, technical, student-made ───────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #F7F8FA;
    color: #1A1A2E;
}

/* Header strip */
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

/* Section labels */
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

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2E6EE;
    border-top: 3px solid #3B5BDB;
    border-radius: 4px;
    padding: 16px 20px;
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
    font-size: 1.35rem;
    font-weight: 600;
    color: #1A1A2E;
    line-height: 1.2;
}
.metric-card .sub {
    font-size: 0.75rem;
    color: #8892A4;
    margin-top: 2px;
}

/* Severity badges */
.badge-low    { background:#ECFDF3; color:#166534; border:1px solid #BBF7D0; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }
.badge-medium { background:#FFFBEB; color:#92400E; border:1px solid #FDE68A; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }
.badge-high   { background:#FEF2F2; color:#991B1B; border:1px solid #FECACA; padding:2px 10px; border-radius:3px; font-size:0.8rem; font-weight:500; }

/* Warning box */
.warning-box {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #F59E0B;
    border-radius: 3px;
    padding: 10px 14px;
    font-size: 0.82rem;
    color: #78350F;
    margin: 8px 0;
}

/* Case cards */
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

/* Recommendation block */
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
    min-width: 110px;
    padding-top: 1px;
}

/* KPI table */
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

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E6EE;
}

/* Streamlit default overrides */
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
.stTextInput > div > input, .stTextArea > div > textarea {
    border: 1px solid #D1D5E0;
    border-radius: 3px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.85rem;
    background: #FAFBFD;
}
.stTextInput > div > input:focus, .stTextArea > div > textarea:focus {
    border-color: #3B5BDB;
    box-shadow: 0 0 0 2px rgba(59,91,219,0.12);
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Maintenance AI — Decision Support System</h1>
    <p>NLP &nbsp;/&nbsp; RAG &nbsp;/&nbsp; Machine Learning &nbsp;/&nbsp; Explainable AI</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    # Charger les noms d'équipements au démarrage
    @st.cache_data(ttl=300)
    def load_equipment_names():
        try:
            r = requests.get(f"{API}/equipment/search", timeout=5)
            return r.json().get("results", [])
        except Exception:
            return []

    eq_names = load_equipment_names()

    st.markdown('<div class="section-label">New Incident</div>',
                unsafe_allow_html=True)

    description    = st.text_area("Description", height=110,
                                   placeholder="Describe the incident...",
                                   label_visibility="collapsed")

    # Autocomplete sur equipment
    eq_query = st.text_input("Equipment name", placeholder="Type to search...")

    # Recherche dynamique si l'utilisateur tape
    if eq_query and len(eq_query) >= 2:
        try:
            r_search = requests.get(
                f"{API}/equipment/search",
                params={"q": eq_query, "limit": 8},
                timeout=3
            )
            suggestions = r_search.json().get("results", [])
        except Exception:
            suggestions = []

        if suggestions:
            equipment = st.selectbox(
                "Select equipment",
                options=[""] + suggestions,
                format_func=lambda x: x if x else "— type to refine —",
                label_visibility="collapsed"
            )
        else:
            equipment = eq_query
            st.caption("No match found — using raw input")
    else:
        equipment = eq_query

    equipment_type = st.text_input("Equipment type", placeholder="Mechanical / Electrical...")
    area           = st.text_input("Area", placeholder="Crushing / Flotation...")
    department     = st.text_input("Department", placeholder="Maintenance...")

# ── KPI sidebar panel ─────────────────────────────────────────────
if kpi_btn and kpi_equipment:
    r = requests.post(f"{API}/kpis", json={"equipment_name": kpi_equipment})
    if r.status_code == 200:
        k = r.json()
        st.sidebar.markdown(f"""
        <div style="margin-top:12px">
            <div class="kpi-row"><span class="kpi-k">MTTR</span><span class="kpi-v">{k['mttr_hr']} hr</span></div>
            <div class="kpi-row"><span class="kpi-k">MTBF</span><span class="kpi-v">{k['mtbf_hr']} hr</span></div>
            <div class="kpi-row"><span class="kpi-k">Availability</span><span class="kpi-v">{k['availability_pct']} %</span></div>
            <div class="kpi-row"><span class="kpi-k">Total failures</span><span class="kpi-v">{k['failures']}</span></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.error("Equipment not found.")

# ── Main analysis ─────────────────────────────────────────────────
if analyze:
    if not description:
        st.warning("Enter a maintenance description to continue.")
        st.stop()

    with st.spinner("Running analysis..."):
        r = requests.post(f"{API}/full-report", json={
            "description":    description,
            "equipment":      equipment,
            "equipment_type": equipment_type,
            "area":           area,
            "department":     department
        })

    if r.status_code != 200:
        st.error(f"API returned {r.status_code}: {r.text}")
        st.stop()

    data = r.json()
    pred = data["prediction"]
    sim  = data["similar_cases"]
    kpis = data["kpis"]
    shap = data["shap"]

    # ── Section 1 — Predictions ───────────────────────────────────
    st.markdown('<div class="section-label">Predictions</div>', unsafe_allow_html=True)

    sev = pred["severity"]
    sev_badge = f'<span class="badge-{sev.lower()}">{sev}</span>'
    conf_pct  = round(pred.get("confidence", 0) * 100, 1)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Predicted Cause</div>
            <div class="value">{pred['cause']}</div>
            <div class="sub">Confidence: {conf_pct}%</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Estimated Duration</div>
            <div class="value">{pred['duration_hr']} hr</div>
            <div class="sub">Regression model output</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Severity</div>
            <div class="value">{sev_badge}</div>
            <div class="sub">Based on predicted duration</div>
        </div>""", unsafe_allow_html=True)

    if pred.get("warning"):
        st.markdown(f'<div class="warning-box">Low confidence prediction — human review recommended before action.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 2 — Cause probabilities + SHAP ────────────────────
    col_prob, col_shap = st.columns(2)

    with col_prob:
        st.markdown('<div class="section-label">Cause Probability Distribution</div>', unsafe_allow_html=True)
        proba_df = pd.DataFrame(
            list(pred["cause_proba"].items()),
            columns=["Cause", "Probability"]
        ).sort_values("Probability", ascending=True).tail(12)

        fig = px.bar(
            proba_df, x="Probability", y="Cause", orientation="h",
            color="Probability",
            color_continuous_scale=[[0, "#E8EAF0"], [1, "#3B5BDB"]],
        )
        fig.update_layout(
            height=340,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=0, r=10, t=10, b=10),
            font=dict(family="IBM Plex Sans", size=11, color="#1A1A2E"),
            coloraxis_showscale=False,
            xaxis=dict(gridcolor="#F0F2F7", title=""),
            yaxis=dict(title="")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_shap:
        st.markdown('<div class="section-label">Feature Importance (SHAP)</div>', unsafe_allow_html=True)

        raw_vals = shap["shap_values"]
        if raw_vals and isinstance(raw_vals[0], list):
            raw_vals = raw_vals[0]
        shap_vals_clean = [float(v) for v in raw_vals]

        shap_df = pd.DataFrame({
            "Feature":    shap["feature_names"],
            "SHAP Value": shap_vals_clean
        }).sort_values("SHAP Value", key=lambda s: s.abs(), ascending=True)

        colors = ["#EF4444" if v < 0 else "#3B5BDB" for v in shap_df["SHAP Value"]]
        fig2 = px.bar(
            shap_df, x="SHAP Value", y="Feature", orientation="h",
            color="SHAP Value",
            color_continuous_scale=[[0, "#EF4444"], [0.5, "#F0F2F7"], [1, "#3B5BDB"]],
            title=f"Predicted: {shap['predicted_class']}"
        )
        fig2.update_layout(
            height=340,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=0, r=10, t=32, b=10),
            font=dict(family="IBM Plex Sans", size=11, color="#1A1A2E"),
            coloraxis_showscale=False,
            title_font=dict(size=11, color="#6B7490"),
            xaxis=dict(gridcolor="#F0F2F7", title=""),
            yaxis=dict(title="")
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Section 3 — Equipment reliability ────────────────────────
    st.markdown('<div class="section-label">Equipment Reliability</div>', unsafe_allow_html=True)

    if kpis and "error" not in kpis:
        k1, k2, k3, k4 = st.columns(4)
        for col, label, val in [
            (k1, "MTTR",             f"{kpis['mttr_hr']} hr"),
            (k2, "MTBF",             f"{kpis['mtbf_hr']} hr"),
            (k3, "Availability",     f"{kpis['availability_pct']} %"),
            (k4, "Total failures",   str(kpis["failures"])),
        ]:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value">{val}</div>
                </div>""", unsafe_allow_html=True)

        if kpis.get("last_5_causes"):
            st.markdown(
                f'<p style="font-size:0.78rem;color:#6B7490;margin-top:8px;font-family:IBM Plex Mono,monospace;">'
                f'Last 5 causes &nbsp;—&nbsp; '
                + " &nbsp;/&nbsp; ".join(kpis["last_5_causes"])
                + "</p>",
                unsafe_allow_html=True
            )
    else:
        st.markdown('<p style="font-size:0.85rem;color:#6B7490;">No KPI data — equipment name not matched in database.</p>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 4 — Similar cases ─────────────────────────────────
    st.markdown('<div class="section-label">Similar Historical Cases</div>', unsafe_allow_html=True)

    if sim:
        for i, case in enumerate(sim, 1):
            sim_pct  = round(case["similarity"] * 100, 1)
            cause    = case.get("Cause") or "—"
            action   = case.get("Action") or "No action recorded"
            eq_name  = case.get("Equipement Name") or "—"
            dept     = case.get("Departement") or "—"
            duration = case.get("Repair_Time_hr", "—")
            desc     = case.get("Description") or "—"

            st.markdown(f"""
            <div class="case-card">
                <span class="case-num">Case {i:02d}</span>
                <span class="case-sim">Similarity: {sim_pct}%</span>
                <div style="clear:both"></div>
                <div class="case-desc">{desc}</div>
                <div class="case-row">Cause &nbsp;<span>{cause}</span></div>
                <div class="case-row">Action &nbsp;<span>{action}</span></div>
                <div class="case-row">Duration &nbsp;<span>{duration} hr</span> &nbsp;&nbsp; Equipment &nbsp;<span>{eq_name}</span> &nbsp;&nbsp; Dept &nbsp;<span>{dept}</span></div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<p style="font-size:0.85rem;color:#6B7490;">No similar cases found in the database.</p>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 5 — Recommendation ───────────────────────────────
    st.markdown('<div class="section-label">Maintenance Recommendation</div>', unsafe_allow_html=True)

    actions = [c.get("Action", "") for c in sim if c.get("Action")]
    actions_text = "<br>".join(f"&nbsp;&nbsp;{a}" for a in actions[:3]) if actions else "No historical actions available"

    st.markdown(f"""
    <div class="rec-block">
        <div class="rec-row">
            <span class="rec-key">Diagnosis</span>
            <span>Probable cause is <strong>{pred['cause']}</strong> — based on ML prediction
            ({conf_pct}% confidence) and {len(sim)} similar historical case(s).</span>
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
            <span>MTTR {kpis.get('mttr_hr','—')} hr &nbsp;/&nbsp; MTBF {kpis.get('mtbf_hr','—')} hr &nbsp;/&nbsp; Availability {kpis.get('availability_pct','—')}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)