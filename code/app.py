"""
Intelligent Financial Anomaly Detection System
Main Streamlit application.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import validate_dataframe, generate_sample_data
from detector import apply_rules
from ml_model import ml_anomaly_detection
from ai_explainer import explain_dataframe

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Financial Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Dark professional theme via custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0e1117; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }
    
    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .kpi-card h2 { color: #58a6ff; margin: 0; font-size: 2rem; }
    .kpi-card p  { color: #8b949e; margin: 4px 0 0; font-size: 0.9rem; }
    
    /* Insight cards */
    .insight-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .insight-card .tag-critical { color: #f85149; font-weight: 700; }
    .insight-card .tag-high     { color: #f0883e; font-weight: 700; }
    .insight-card .tag-moderate { color: #d29922; font-weight: 700; }
    .insight-card .tag-low      { color: #3fb950; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Sidebar — Data Input
# ──────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("🛡️ Anomaly Detector")
    st.markdown("---")

    input_mode = st.radio("Input Method", ["Upload CSV", "Manual Entry", "Use Sample Data"], index=2)

    df_input: pd.DataFrame | None = None
    warnings: list[str] = []

    if input_mode == "Upload CSV":
        uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
        if uploaded:
            try:
                df_raw = pd.read_csv(uploaded)
                df_input, warnings = validate_dataframe(df_raw)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")

    elif input_mode == "Manual Entry":
        st.subheader("Enter Transaction")
        with st.form("manual_form"):
            txn_id = st.text_input("Transaction ID", value="TXN-MANUAL-001")
            amount = st.number_input("Amount ($)", min_value=0.01, value=1500.00, step=50.0)
            hour = st.slider("Hour of Day (0-23)", 0, 23, 14)
            location = st.text_input("Location", value="New York")
            submitted = st.form_submit_button("Analyze")
            if submitted:
                if not txn_id.strip():
                    st.warning("Transaction ID is required.")
                elif not location.strip():
                    st.warning("Location is required.")
                else:
                    df_input = pd.DataFrame([{
                        "transaction_id": txn_id.strip(),
                        "amount": amount,
                        "time": hour,
                        "location": location.strip(),
                    }])

    else:  # Sample data
        df_input = generate_sample_data(200)

# ──────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────
st.markdown("## 🛡️ Intelligent Financial Anomaly Detection System")

if df_input is None or df_input.empty:
    st.info("👈 Upload a CSV, enter a transaction manually, or select **Use Sample Data** in the sidebar.")
    st.stop()

# Show warnings
for w in warnings:
    st.warning(w)

# ──────────────────────────────────────────────
# Pipeline: Rules → ML → Combine → Explain
# ──────────────────────────────────────────────
with st.spinner("Running anomaly detection pipeline…"):
    df = apply_rules(df_input)
    df = ml_anomaly_detection(df)
    # Combined risk score: 50% rule-based + 50% ML
    df["risk_score"] = np.round(0.5 * df["rule_score"] + 0.5 * df["ml_score"], 4)
    df["risk_label"] = pd.cut(
        df["risk_score"],
        bins=[-0.01, 0.3, 0.5, 0.75, 1.01],
        labels=["Low", "Moderate", "High", "Critical"],
    )
    df = explain_dataframe(df)

# ──────────────────────────────────────────────
# KPI Cards
# ──────────────────────────────────────────────
total = len(df)
high_risk = int((df["risk_score"] >= 0.5).sum())
avg_risk = float(df["risk_score"].mean())

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <h2>{total}</h2>
        <p>Total Transactions</p>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="kpi-card">
        <h2 style="color:#f85149">{high_risk}</h2>
        <p>High-Risk Transactions</p>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="kpi-card">
        <h2 style="color:#d29922">{avg_risk:.3f}</h2>
        <p>Average Risk Score</p>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ──────────────────────────────────────────────
# Charts
# ──────────────────────────────────────────────
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("📊 Risk Score Distribution")
    fig_hist = px.histogram(
        df, x="risk_score", nbins=30,
        color_discrete_sequence=["#58a6ff"],
        template="plotly_dark",
    )
    fig_hist.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#161b22",
        xaxis_title="Risk Score", yaxis_title="Count",
        margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_chart2:
    st.subheader("🏷️ Risk Category Breakdown")
    risk_counts = df["risk_label"].value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Count"]
    color_map = {"Low": "#3fb950", "Moderate": "#d29922", "High": "#f0883e", "Critical": "#f85149"}
    fig_pie = px.pie(
        risk_counts, names="Risk Level", values="Count",
        color="Risk Level", color_discrete_map=color_map,
        template="plotly_dark",
    )
    fig_pie.update_layout(paper_bgcolor="#0e1117", margin=dict(t=20, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)

# Scatter: amount vs time colored by risk
st.subheader("🔍 Transaction Map — Amount vs. Time")
fig_scatter = px.scatter(
    df, x="time", y="amount", color="risk_score",
    hover_data=["transaction_id", "location", "risk_label"],
    color_continuous_scale="YlOrRd",
    template="plotly_dark",
)
fig_scatter.update_layout(
    paper_bgcolor="#0e1117", plot_bgcolor="#161b22",
    xaxis_title="Hour of Day", yaxis_title="Amount ($)",
    margin=dict(t=20, b=40),
)
st.plotly_chart(fig_scatter, use_container_width=True)

st.markdown("---")

# ──────────────────────────────────────────────
# Results Table
# ──────────────────────────────────────────────
st.subheader("📋 Transaction Analysis Results")
display_cols = ["transaction_id", "amount", "time", "location",
                "high_amount", "late_night", "foreign_location",
                "rule_score", "ml_anomaly", "ml_score", "risk_score", "risk_label"]
st.dataframe(
    df[display_cols].style.background_gradient(subset=["risk_score"], cmap="YlOrRd"),
    use_container_width=True,
    height=400,
)

# Download button
csv_bytes = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Results as CSV",
    data=csv_bytes,
    file_name="anomaly_detection_results.csv",
    mime="text/csv",
)

st.markdown("---")

# ──────────────────────────────────────────────
# AI Insights
# ──────────────────────────────────────────────
st.subheader("🤖 AI-Generated Insights")

flagged = df[df["risk_score"] >= 0.3].sort_values("risk_score", ascending=False).head(20)

if flagged.empty:
    st.success("No significant anomalies detected. All transactions appear normal.")
else:
    for _, row in flagged.iterrows():
        score = row["risk_score"]
        if score >= 0.75:
            tag_class, tag_text = "tag-critical", "CRITICAL"
        elif score >= 0.50:
            tag_class, tag_text = "tag-high", "HIGH"
        else:
            tag_class, tag_text = "tag-moderate", "MODERATE"

        st.markdown(f"""
        <div class="insight-card">
            <strong>{row['transaction_id']}</strong> &nbsp;
            <span class="{tag_class}">[{tag_text}]</span> &nbsp;
            <span style="color:#8b949e">Score: {score:.3f} &nbsp;|&nbsp; ${row['amount']:,.2f} &nbsp;|&nbsp; {row['location']} &nbsp;|&nbsp; {row['time']}:00</span>
            <br><span style="color:#c9d1d9; font-size:0.9rem">{row['ai_explanation']}</span>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align:center; color:#484f58; padding:40px 0 20px;">
    Intelligent Financial Anomaly Detection System • Built with Streamlit & Scikit-Learn
</div>
""", unsafe_allow_html=True)
