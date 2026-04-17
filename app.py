"""
app.py
Streamlit dashboard for the Churn Prediction & Intervention System.

Run: streamlit run app.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="ChurnGuard · Prediction & Retention Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  .main { background: #0A0F1E; }
  .block-container { padding: 2rem 2.5rem; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #0D1425 !important; border-right: 1px solid #1E2D45; }
  [data-testid="stSidebar"] * { color: #94A3B8 !important; }
  [data-testid="stSidebar"] h1,h2,h3 { color: #F1F5F9 !important; }

  /* Cards */
  .metric-card {
    background: linear-gradient(135deg, #111827 0%, #1A2540 100%);
    border: 1px solid #1E3A5F;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 0.6rem;
  }
  .metric-card .label { font-size: 0.78rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.1em; }
  .metric-card .value { font-size: 2rem; font-weight: 700; color: #F1F5F9; font-family: 'JetBrains Mono', monospace; }
  .metric-card .delta { font-size: 0.82rem; color: #22D3EE; }

  /* Risk badges */
  .badge-critical { background:#4A1942; color:#F472B6; border:1px solid #9D174D; padding:3px 10px; border-radius:6px; font-weight:600; font-size:0.82rem; }
  .badge-high     { background:#431407; color:#FB923C; border:1px solid #9A3412; padding:3px 10px; border-radius:6px; font-weight:600; font-size:0.82rem; }
  .badge-medium   { background:#422006; color:#FBBF24; border:1px solid #92400E; padding:3px 10px; border-radius:6px; font-weight:600; font-size:0.82rem; }
  .badge-low      { background:#052E16; color:#4ADE80; border:1px solid #166534; padding:3px 10px; border-radius:6px; font-weight:600; font-size:0.82rem; }

  /* Intervention card */
  .intervention-card {
    background: #111827;
    border-left: 4px solid #4F46E5;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin: 0.6rem 0;
  }
  .intervention-card.critical { border-left-color: #EC4899; }
  .intervention-card.high     { border-left-color: #F97316; }
  .intervention-card.medium   { border-left-color: #F59E0B; }
  .int-title { font-weight: 600; color: #E2E8F0; font-size: 0.95rem; }
  .int-meta  { font-size: 0.78rem; color: #64748B; margin: 3px 0 6px; }
  .int-rationale { font-size: 0.83rem; color: #94A3B8; }
  .int-impact    { font-size: 0.83rem; color: #22D3EE; font-weight:500; }

  /* Section header */
  .section-header {
    font-size: 1.05rem; font-weight: 600; color: #CBD5E1;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 0.4rem; margin: 1.4rem 0 1rem;
  }

  h1 { color: #F1F5F9 !important; }
  h2, h3 { color: #CBD5E1 !important; }
  p, li, label { color: #94A3B8 !important; }
</style>
""", unsafe_allow_html=True)


# ── Load helpers (lazy) ───────────────────────────────────────────────────────
ARTIFACT_DIR = "artifacts"

@st.cache_resource
def get_model():
    from predict import load_model
    return load_model(artifact_dir=ARTIFACT_DIR)

@st.cache_data
def load_metrics():
    path = os.path.join(ARTIFACT_DIR, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

@st.cache_data
def load_history():
    path = os.path.join(ARTIFACT_DIR, "history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def model_ready():
    return os.path.exists(os.path.join(ARTIFACT_DIR, "best_model.pt"))


# ── Colour helpers ────────────────────────────────────────────────────────────
TIER_COLORS = {
    "Critical": "#EC4899",
    "High":     "#F97316",
    "Medium":   "#F59E0B",
    "Low":      "#4ADE80",
}

def gauge_chart(prob: float) -> go.Figure:
    color = TIER_COLORS[_tier(prob)]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": "#F1F5F9", "family": "JetBrains Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#475569"}},
            "bar":  {"color": color, "thickness": 0.28},
            "bgcolor": "#1E293B",
            "bordercolor": "#1E293B",
            "steps": [
                {"range": [0, 25],  "color": "#052E16"},
                {"range": [25, 50], "color": "#1C1917"},
                {"range": [50, 75], "color": "#1C1409"},
                {"range": [75, 100],"color": "#2D0F1F"},
            ],
            "threshold": {"line": {"color": color, "width": 4}, "value": prob * 100},
        },
    ))
    fig.update_layout(
        height=240, margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="#0A0F1E", font_color="#94A3B8",
    )
    return fig


def _tier(prob: float) -> str:
    if prob >= 0.75: return "Critical"
    if prob >= 0.50: return "High"
    if prob >= 0.25: return "Medium"
    return "Low"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ ChurnGuard")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔍 Predict Single Customer", "📊 Model Performance", "📖 About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    **Project**: BCSE332L – Deep Learning  
    **Model**: ChurnNet (PyTorch)  
    **Dataset**: IBM Telco Churn  
    """)

    if model_ready():
        st.success("✅ Model loaded")
    else:
        st.error("⚠️ Run `python run_training.py` first")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Predict Single Customer
# ══════════════════════════════════════════════════════════════════════════════
if "Predict" in page:

    st.markdown("# 🔍 Customer Churn Prediction")
    st.markdown("Fill in the customer profile below to get a churn probability and personalised retention plan.")

    if not model_ready():
        st.warning("⚠️  No trained model found. Please run `python run_training.py` first.")
        st.stop()

    # ── Input form ────────────────────────────────────────────────────────────
    with st.expander("📋 Customer Profile", expanded=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            gender    = st.selectbox("Gender",          ["Male", "Female"])
            senior    = st.selectbox("Senior Citizen",  ["No", "Yes"])
            partner   = st.selectbox("Has Partner",     ["No", "Yes"])
            dependents= st.selectbox("Has Dependents",  ["No", "Yes"])

        with c2:
            st.markdown("**Subscription**")
            tenure    = st.slider("Tenure (months)", 0, 72, 12)
            contract  = st.selectbox("Contract Type",   ["Month-to-month", "One year", "Two year"])
            monthly   = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment   = st.selectbox("Payment Method",
                                     ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

        with c3:
            st.markdown("**Services**")
            phone     = st.selectbox("Phone Service",    ["Yes", "No"])
            multi     = st.selectbox("Multiple Lines",   ["No", "Yes", "No phone service"])
            internet  = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            security  = st.selectbox("Online Security",  ["No", "Yes", "No internet service"])
            backup    = st.selectbox("Online Backup",    ["No", "Yes", "No internet service"])
            device    = st.selectbox("Device Protection",["No", "Yes", "No internet service"])
            tech      = st.selectbox("Tech Support",     ["No", "Yes", "No internet service"])
            tv        = st.selectbox("Streaming TV",     ["No", "Yes", "No internet service"])
            movies    = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    num_addons = sum([
        security == "Yes", backup == "Yes", device == "Yes",
        tech == "Yes", tv == "Yes", movies == "Yes",
    ])

    total_charges = monthly * tenure if tenure > 0 else monthly

    customer = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multi,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total_charges,
        "_num_add_ons": num_addons,
    }

    predict_btn = st.button("🚀 Predict Churn & Generate Plan", use_container_width=True, type="primary")

    if predict_btn:
        with st.spinner("Running inference…"):
            from predict import predict_single
            result = predict_single(customer, artifact_dir=ARTIFACT_DIR)

        prob = result["churn_probability"]
        tier = result["risk_tier"]

        # ── Result layout ──────────────────────────────────────────────────
        st.markdown("---")
        r1, r2 = st.columns([1, 2])

        with r1:
            st.plotly_chart(gauge_chart(prob), use_container_width=True)
            badge_cls = tier.lower()
            st.markdown(
                f"<div style='text-align:center'>"
                f"<span class='badge-{badge_cls}'>{tier} Risk</span>"
                f"</div>",
                unsafe_allow_html=True
            )
            st.markdown(f"<br><div style='text-align:center;color:#94A3B8;font-size:0.85rem'>"
                        f"Primary driver:<br><b style='color:#CBD5E1'>{result['primary_driver']}</b></div>",
                        unsafe_allow_html=True)

        with r2:
            st.markdown(f"<div class='section-header'>📋 Retention Action Plan</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='background:#0D1425;border-radius:8px;padding:0.8rem 1rem;margin-bottom:1rem;"
                        f"color:#CBD5E1;font-size:0.9rem'>{result['summary']}</div>", unsafe_allow_html=True)

            for iv in result["interventions"]:
                urgency_cls = iv["urgency"]
                urgency_label = iv["urgency"].upper()
                cat_icons = {"discount":"💰","outreach":"📞","education":"📚","upgrade":"⬆️","support":"🔧"}
                icon = cat_icons.get(iv["category"], "•")
                st.markdown(f"""
                <div class='intervention-card {urgency_cls}'>
                  <div class='int-title'>{icon} {iv['action']}</div>
                  <div class='int-meta'>Urgency: <b>{urgency_label}</b> &nbsp;|&nbsp; Owner: {iv['owner']}</div>
                  <div class='int-rationale'>{iv['rationale']}</div>
                  <div class='int-impact'>Expected impact: {iv['expected_impact']}</div>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif "Performance" in page:

    st.markdown("# 📊 Model Performance")

    metrics = load_metrics()
    history = load_history()

    if metrics is None:
        st.warning("No metrics found. Run `python run_training.py` first.")
        st.stop()

    # ── KPI cards ──────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    kpis = [
        ("AUC-ROC",    metrics.get("auc_roc", 0),    "Target: > 0.80"),
        ("Accuracy",   metrics.get("accuracy", 0),   "Overall"),
        ("F1 Score",   metrics.get("f1", 0),          "Churned class"),
        ("Precision",  metrics.get("precision", 0),   "Churned class"),
        ("Recall",     metrics.get("recall", 0),       "Churned class"),
    ]
    for col, (label, val, sub) in zip([m1,m2,m3,m4,m5], kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='label'>{label}</div>
              <div class='value'>{val:.3f}</div>
              <div class='delta'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Training curves ────────────────────────────────────────────────────
    if history:
        epochs = list(range(1, len(history["train_loss"]) + 1))
        tab1, tab2 = st.tabs(["Loss Curves", "AUC & F1"])

        BG  = "#0A0F1E"
        GRID= "#1E293B"

        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=epochs, y=history["train_loss"],
                                     name="Train Loss", line=dict(color="#4F46E5", width=2.5)))
            fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"],
                                     name="Val Loss",   line=dict(color="#22D3EE", width=2.5)))
            fig.update_layout(
                paper_bgcolor=BG, plot_bgcolor=BG,
                font_color="#94A3B8",
                xaxis=dict(gridcolor=GRID, title="Epoch"),
                yaxis=dict(gridcolor=GRID, title="Loss"),
                legend=dict(bgcolor="#111827", bordercolor=GRID),
                height=350, margin=dict(l=40,r=20,t=20,b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=epochs, y=history["val_auc"],
                                      name="Val AUC-ROC", line=dict(color="#22D3EE", width=2.5)))
            fig2.add_trace(go.Scatter(x=epochs, y=history["val_f1"],
                                      name="Val F1",      line=dict(color="#F59E0B", width=2.5)))
            fig2.update_layout(
                paper_bgcolor=BG, plot_bgcolor=BG, font_color="#94A3B8",
                xaxis=dict(gridcolor=GRID, title="Epoch"),
                yaxis=dict(gridcolor=GRID, title="Score", range=[0, 1]),
                legend=dict(bgcolor="#111827", bordercolor=GRID),
                height=350, margin=dict(l=40,r=20,t=20,b=40),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Confusion matrix ───────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    cm_labels = ["Retained", "Churned"]
    fig_cm = px.imshow(
        cm,
        x=cm_labels, y=cm_labels,
        color_continuous_scale=[[0, "#0D1425"], [1, "#4F46E5"]],
        text_auto=True,
        labels=dict(x="Predicted", y="Actual"),
    )
    fig_cm.update_layout(
        paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
        font_color="#94A3B8", height=320,
        coloraxis_showscale=False,
        margin=dict(l=60, r=20, t=20, b=60),
    )
    fig_cm.update_traces(textfont_size=18, textfont_color="#F1F5F9")
    st.plotly_chart(fig_cm, use_container_width=True)

    # ── Saved plots ────────────────────────────────────────────────────────
    img_dir = ARTIFACT_DIR
    for fname, caption in [
        ("roc_pr_curves.png",   "ROC & Precision-Recall Curves"),
        ("training_curves.png", "Training Loss & Metric Curves (Matplotlib)"),
    ]:
        path = os.path.join(img_dir, fname)
        if os.path.exists(path):
            st.markdown(f"<div class='section-header'>{caption}</div>", unsafe_allow_html=True)
            st.image(path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – About
# ══════════════════════════════════════════════════════════════════════════════
elif "About" in page:

    st.markdown("# 📖 About ChurnGuard")

    st.markdown("""
    ## Project Overview
    **ChurnGuard** is an end-to-end churn prediction system built for the BCSE332L Deep Learning course.  
    It combines a deep neural network trained on tabular customer data with a rule-based intervention engine
    to transform raw churn probability scores into **actionable retention strategies**.

    ## Architecture

    | Component | Detail |
    |-----------|--------|
    | Model | ChurnNet – deep residual MLP (PyTorch) |
    | Loss | Focal Loss (handles class imbalance) |
    | Optimiser | AdamW + Cosine LR Scheduler |
    | Regularisation | BatchNorm, Dropout, Weight Decay |
    | Dataset | IBM Telco Customer Churn (7,043 customers) |
    | Features | 20 raw + 5 engineered = 25 total |

    ## Intervention Engine
    The engine maps churn probability and key customer signals to one of five action categories:
    - 💰 **Discount** – Pricing-based retention offers
    - 📞 **Outreach** – Human-led engagement
    - 📚 **Education** – Feature walkthroughs, onboarding
    - ⬆️ **Upgrade** – Cross-sell/upsell add-on bundles
    - 🔧 **Support** – Proactive technical assistance

    """)