import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("models/student_performance_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")
DATA_PATH = Path("data/Student_Performance.csv")
HEATMAP_PATH = Path("reports/correlation_heatmap.png")
AVP_PATH = Path("reports/actual_vs_predicted.png")
DIST_PATH = Path("reports/distributions.png")

# Clean SaaS-style CSS aur default menu/footer hide karna
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.hero-header {
    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
    color: #FFFFFF;
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
}
.hero-header h1 {margin: 0; font-size: 1.9rem; color: #FFFFFF;}
.hero-header p {margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.98rem;}
.result-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
.score-value {
    font-size: 3rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0.25rem 0;
}
.band-badge {
    display: inline-block;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.4rem;
}
.tip-box {
    background: #F1F5F9;
    border-left: 4px solid #2563EB;
    padding: 0.85rem 1rem;
    border-radius: 8px;
    margin-top: 0.8rem;
    color: #0F172A;
    font-size: 0.93rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)

st.markdown("""
<div class="hero-header">
<h1>Student Performance Prediction System</h1>
<p>Machine Learning & Data Science Web App | Live Performance Index Estimator (10-100 Scale)</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Model file nahi mili. Pehle terminal mein `python train.py` run karein.")
    st.stop()

pipeline = load_pipeline()

# Sidebar inputs & one-click demo presets
PRESETS = {
    "Average Student": (5, 75, "No", 7, 3),
    "Needs Support": (2, 45, "No", 5, 1),
    "Top Performer": (9, 95, "Yes", 8, 8),
}

with st.sidebar:
    st.header("Student Profile Controls")
    preset = st.selectbox(
        "Quick Demo Profile Chunein",
        options=list(PRESETS.keys()),
        index=0,
    )
    d_hours, d_prev, d_extra, d_sleep, d_papers = PRESETS[preset]

    st.divider()
    hours_studied = st.slider(
        "Hours Studied (per day)", 0, 16, d_hours, key=f"hours_{preset}"
    )
    previous_scores = st.slider(
        "Previous Test Score", 0, 100, d_prev, key=f"prev_{preset}"
    )
    extracurricular = st.selectbox(
        "Extracurricular Activities",
        ["Yes", "No"],
        index=["Yes", "No"].index(d_extra),
        key=f"extra_{preset}",
    )
    sleep_hours = st.slider(
        "Sleep Hours (per day)", 1, 14, d_sleep, key=f"sleep_{preset}"
    )
    sample_papers = st.slider(
        "Sample Question Papers Practiced", 0, 30, d_papers, key=f"papers_{preset}"
    )

    st.divider()
    st.caption(
        "Group Project Team:\n"
        "- Anubhav Mishra (2518040010028)\n"
        "- Sachin Verma (2518040010050)\n"
        "- Shyam Mishra (2518040010053)"
    )

input_df = pd.DataFrame([{
    "Hours Studied": hours_studied,
    "Previous Scores": previous_scores,
    "Extracurricular Activities": extracurricular,
    "Sleep Hours": sleep_hours,
    "Sample Question Papers Practiced": sample_papers,
}])

raw_pred = float(pipeline.predict(input_df)[0])
score = max(10.0, min(100.0, raw_pred))

if score >= 85:
    band, color, bg, tip = (
        "Excellent",
        "#15803D",
        "#DCFCE7",
        "Strong study routine aur solid past score. Consistency maintain rakhein.",
    )
elif score >= 70:
    band, color, bg, tip = (
        "Good",
        "#1D4ED8",
        "#DBEAFE",
        "Accha score expected hai. 2-3 extra sample papers practice karne se score aur upar ja sakta hai.",
    )
elif score >= 50:
    band, color, bg, tip = (
        "Moderate",
        "#B45309",
        "#FEF3C7",
        "Daily focused study hours thode badhane aur revision routine set karne ki zaroorat hai.",
    )
else:
    band, color, bg, tip = (
        "Needs Support",
        "#B91C1C",
        "#FEE2E2",
        "Core concepts par focus karein, sleep schedule balance rakhein aur guided practice shuru karein.",
    )

if sleep_hours < 6:
    tip += " (Note: Kam neend se focus aur recall par negative asar pad sakta hai.)"

tab_pred, tab_metrics, tab_data = st.tabs(
    ["Live Predictor", "Model Insights & Charts", "Dataset & Project Info"]
)

with tab_pred:
    st.markdown(f"""
<div class="result-card" style="border-left: 6px solid {color};">
<div style="font-size: 0.9rem; color: #64748B; font-weight: 600;">PREDICTED PERFORMANCE INDEX</div>
<div class="score-value" style="color: {color};">{score:.2f} <span style="font-size: 1.3rem; color: #64748B;">/ 100</span></div>
<span class="band-badge" style="color: {color}; background: {bg};">{band}</span>
</div>
""", unsafe_allow_html=True)

    st.progress(int(round(score)))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Study Hours", f"{hours_studied} hrs/day")
    c2.metric("Previous Score", f"{previous_scores} / 100")
    c3.metric("Sleep Hours", f"{sleep_hours} hrs/day")
    c4.metric("Sample Papers", f"{sample_papers}")

    st.markdown(f'<div class="tip-box"><strong>Actionable Insight:</strong> {tip}</div>', unsafe_allow_html=True)
    st.caption("Slider change karte hi prediction real-time update hota hai. Yeh estimate synthetic benchmark dataset par trained hai.")

with tab_metrics:
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Model", metrics["best_model"])
        m2.metric("Test MAE", metrics["test_mae"])
        m3.metric("Test RMSE", metrics["test_rmse"])
        m4.metric("Test R² Score", metrics["test_r2"])

        st.subheader("5-Fold Cross-Validation Comparison (R²)")
        cv_df = pd.DataFrame(
            list(metrics["cv_r2_scores"].items()),
            columns=["Model", "CV R2"],
        ).set_index("Model")
        st.bar_chart(cv_df)
    else:
        st.info("`models/metrics.json` abhi available nahi hai. `python train.py` run karein.")

    g1, g2 = st.columns(2)
    with g1:
        if AVP_PATH.exists():
            st.image(str(AVP_PATH), caption="Actual vs. Predicted Scores (Test Set)")
    with g2:
        if HEATMAP_PATH.exists():
            st.image(str(HEATMAP_PATH), caption="Feature Correlation Heatmap")

with tab_data:
    st.subheader("Project Team Members")
    team_df = pd.DataFrame([
        {"Name": "Anubhav Mishra", "Roll No.": "2518040010028"},
        {"Name": "Sachin Verma", "Roll No.": "2518040010050"},
        {"Name": "Shyam Mishra", "Roll No.": "2518040010053"},
    ])
    st.dataframe(team_df, hide_index=True)

    st.subheader("Dataset Preview (Top 10 Rows)")
    if DATA_PATH.exists():
        preview_df = pd.read_csv(DATA_PATH)
        st.dataframe(preview_df.head(10), hide_index=True)
    else:
        st.info("`data/Student_Performance.csv` nahi mili.")

    if DIST_PATH.exists():
        st.image(str(DIST_PATH), caption="Feature Distribution Plots")