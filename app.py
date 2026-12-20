"""
STEP 3 - Web app
----------------
A simple website where anyone can enter a student's details and get a
predicted final score.

Run:  python -m streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Student Performance Predictor", page_icon=":bar_chart:", layout="centered")


@st.cache_resource  # load the model only once, not on every click
def load_model():
    return joblib.load(MODEL_PATH)


def grade_for(score: float) -> str:
    """10-point style grading used in many Indian universities."""
    if score >= 90:
        return "O (Outstanding)"
    if score >= 80:
        return "A+ (Excellent)"
    if score >= 70:
        return "A (Very Good)"
    if score >= 60:
        return "B+ (Good)"
    if score >= 50:
        return "B (Above Average)"
    if score >= 40:
        return "C (Pass)"
    return "F (Needs Improvement)"


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python src/explore.py` and `python src/train.py` first.")
    st.stop()

model = load_model()

st.title("Student Performance Predictor")
st.write(
    "Enter a student's study habits and background to predict their final exam score. "
    "The model was trained on 1,000 student records using Scikit-learn."
)

# ---- Inputs ------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    study_hours = st.slider("Study hours per week", 0.0, 40.0, 15.0, 0.5)
    attendance = st.slider("Attendance (%)", 40.0, 100.0, 80.0, 0.5)
    previous_score = st.slider("Previous exam score", 30, 100, 65)
    sleep_hours = st.slider("Sleep hours per night", 4.0, 10.0, 7.0, 0.5)
with col2:
    tuition = st.slider("Tuition sessions per month", 0, 12, 4)
    extracurricular = st.radio("Extracurricular activities", ["Yes", "No"], horizontal=True)
    internet = st.radio("Internet access at home", ["Yes", "No"], horizontal=True)
    parent_edu = st.selectbox("Parental education", ["School", "Graduate", "Postgraduate"])

student = pd.DataFrame(
    [
        {
            "study_hours_per_week": study_hours,
            "attendance_percent": attendance,
            "previous_exam_score": previous_score,
            "sleep_hours": sleep_hours,
            "tuition_sessions_per_month": tuition,
            "extracurricular": extracurricular,
            "internet_access": internet,
            "parental_education": parent_edu,
        }
    ]
)

# ---- Prediction --------------------------------------------------------------
score = float(np.clip(model.predict(student)[0], 0, 100))

st.divider()
m1, m2 = st.columns(2)
m1.metric("Predicted final score", f"{score:.1f} / 100")
m2.metric("Expected grade", grade_for(score))

# ---- What-if analysis: how does study time change the score? ------------------
st.subheader("What if the student studies more?")
hours_range = np.arange(0, 40.5, 0.5)
what_if = pd.concat([student] * len(hours_range), ignore_index=True)
what_if["study_hours_per_week"] = hours_range
what_if_scores = np.clip(model.predict(what_if), 0, 100)

fig = go.Figure()
fig.add_trace(
    go.Scatter(x=hours_range, y=what_if_scores, mode="lines",
               line=dict(color="#3B6EA8", width=3), name="Predicted score")
)
fig.add_trace(
    go.Scatter(x=[study_hours], y=[score], mode="markers",
               marker=dict(color="#C0392B", size=12), name="Current input")
)
fig.update_layout(
    xaxis_title="Study hours per week",
    yaxis_title="Predicted final score",
    height=380,
    margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", y=-0.25),
)
st.plotly_chart(fig, width="stretch")

# ---- Model info --------------------------------------------------------------
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    with st.expander("About the model"):
        st.write(
            f"**Best model:** {metrics['best_model']}  \n"
            f"**R² score:** {metrics['r2']}  \n"
            f"**Average error (MAE):** about {metrics['mae']:.1f} marks"
        )
        st.dataframe(pd.DataFrame(metrics["all_models"]), hide_index=True)

st.caption("Built with Python, Pandas, Scikit-learn, Plotly and Streamlit.")
